import math
import random
import shutil
import time
from dataclasses import replace

from .config import CACHE, Config
from .dataset import build_vocabulary, load_data, make_loader, split_data

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torchmetrics import MeanAbsoluteError
from transformers import AutoConfig, AutoModel, AutoTokenizer


def get_device(config):
    if config.DEVICE != "auto":
        return torch.device(config.DEVICE)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)


def set_requires_grad(module, prefixes):
    for name, parameter in module.named_parameters():
        parameter.requires_grad_(name.startswith(prefixes))


class MultimodalModel(nn.Module):
    def __init__(self, config, vocab_size, pretrained=True):
        super().__init__()
        if pretrained:
            self.text_encoder = AutoModel.from_pretrained(config.TEXT_MODEL, use_safetensors=True)
        else:
            self.text_encoder = AutoModel.from_config(AutoConfig.from_pretrained(config.TEXT_MODEL))
        self.image_encoder = timm.create_model(
            config.IMAGE_MODEL, pretrained=pretrained, num_classes=0,
        )
        self.text_projection = nn.Linear(self.text_encoder.config.hidden_size + vocab_size, config.HIDDEN_DIM)
        self.image_projection = nn.Linear(self.image_encoder.num_features, config.HIDDEN_DIM)
        self.classifier = nn.Sequential(
            nn.Linear(2 * config.HIDDEN_DIM, config.HIDDEN_DIM),
            nn.LayerNorm(config.HIDDEN_DIM),
            nn.GELU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(config.HIDDEN_DIM, 1),
        )

    def forward(self, input_ids, attention_mask, image, ingredients):
        tokens = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1)
        text = (tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        text = self.text_projection(torch.cat((text, ingredients), dim=1))
        image = self.image_projection(self.image_encoder(image))
        return self.classifier(torch.cat((text, image), dim=1)).squeeze(1)


def batch_inputs(batch, device):
    return {
        key: batch[key].to(device)
        for key in ("input_ids", "attention_mask", "image", "ingredients")
    }


def train_epoch(model, loader, optimizer, criterion, config, device, ema=None):
    model.train()
    # При маленьком батче оставляем статистики ImageNet в BatchNorm.
    for layer in model.image_encoder.modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.eval()
    optimizer.zero_grad()
    total_loss = torch.zeros((), device=device)
    steps = len(loader)

    for step, batch in enumerate(loader, 1):
        labels = batch["label"].to(device)
        prediction = model(**batch_inputs(batch, device))
        loss = criterion(prediction, labels / config.CALORIE_SCALE)
        group_start = (step - 1) // config.ACCUM_STEPS * config.ACCUM_STEPS
        group_size = min(config.ACCUM_STEPS, steps - group_start)
        (loss / group_size).backward()
        if step % config.ACCUM_STEPS == 0 or step == steps:
            optimizer.step()
            optimizer.zero_grad()
            if ema is not None:
                ema.update_parameters(model)
        total_loss += loss.detach() * len(labels)

    return total_loss.item() * config.CALORIE_SCALE / len(loader.dataset)


@torch.no_grad()
def predict(model, loader, config, device, flip=False):
    model.eval()
    ids, predictions, labels = [], [], []
    for batch in loader:
        inputs = batch_inputs(batch, device)
        output = model(**inputs)
        if flip:
            inputs["image"] = inputs["image"].flip((-1,))
            output = (output + model(**inputs)) / 2
        ids.extend(batch["dish_id"])
        predictions.append(output * config.CALORIE_SCALE)
        labels.append(batch["label"])
    return pd.DataFrame({
        "dish_id": ids,
        "actual": torch.cat(labels).numpy(),
        "predicted": torch.cat(predictions).cpu().numpy(),
    })


def mae(predictions):
    predicted = torch.tensor(predictions["predicted"].to_numpy(), dtype=torch.float32)
    actual = torch.tensor(predictions["actual"].to_numpy(), dtype=torch.float32)
    return MeanAbsoluteError()(predicted, actual).item()


def train(config: Config):
    set_seed(config.SEED)
    device = get_device(config)
    train_df, val_df, _ = split_data(load_data(config.DATA_DIR), config)
    vocabulary = build_vocabulary(train_df)
    tokenizer = AutoTokenizer.from_pretrained(config.TEXT_MODEL)
    train_loader = make_loader(train_df, vocabulary, tokenizer, config, training=True)
    val_loader = make_loader(val_df, vocabulary, tokenizer, config)

    model = MultimodalModel(config, len(vocabulary), pretrained=config.INIT_PATH is None)
    if config.INIT_PATH is not None:
        initial = torch.load(config.INIT_PATH, map_location="cpu", weights_only=True)
        if initial["vocabulary"] != vocabulary:
            raise ValueError("Словарь не совпадает с исходным чекпойнтом.")
        model.load_state_dict(initial["model_state_dict"])
    else:
        with torch.no_grad():
            model.classifier[-1].bias.fill_(train_df["total_calories"].median() / config.CALORIE_SCALE)
    model = model.to(device)
    set_requires_grad(model.text_encoder, config.TEXT_UNFREEZE)
    set_requires_grad(model.image_encoder, config.IMAGE_UNFREEZE)
    ema = None
    if config.EMA_DECAY > 0:
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(config.EMA_DECAY))
        ema.update_parameters(model)
    optimizer = AdamW([
        {"params": model.text_encoder.parameters(), "lr": config.TEXT_LR},
        {"params": model.image_encoder.parameters(), "lr": config.IMAGE_LR},
        {"params": model.text_projection.parameters(), "lr": config.CLASSIFIER_LR},
        {"params": model.image_projection.parameters(), "lr": config.CLASSIFIER_LR},
        {"params": model.classifier.parameters(), "lr": config.CLASSIFIER_LR},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config.LR_SCHEDULE_EPOCHS)
    criterion = nn.L1Loss()
    config.SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    print(f"Устройство: {device}; обучаемых параметров: {trainable:,}; "
          f"train: {len(train_df)}; validation: {len(val_df)}.", flush=True)

    history = []
    best_mae, best_epoch = math.inf, 0
    started = time.perf_counter()
    for epoch in range(1, config.EPOCHS + 1):
        epoch_started = time.perf_counter()
        train_mae = train_epoch(model, train_loader, optimizer, criterion, config, device, ema=ema)
        evaluated_model = model if ema is None else ema.module
        val_mae = mae(predict(evaluated_model, val_loader, config, device, flip=config.VAL_FLIP))
        seconds = time.perf_counter() - epoch_started
        if not math.isfinite(val_mae):
            raise RuntimeError("Validation MAE не является конечным числом.")
        history.append([epoch, train_mae, val_mae, seconds])
        print(f"Эпоха {epoch:2d} | train MAE {train_mae:.2f} | "
              f"val MAE {val_mae:.2f} ккал | {seconds:.1f} с", flush=True)

        if val_mae < best_mae:
            best_mae, best_epoch = val_mae, epoch
            torch.save({
                "model_state_dict": {k: v.detach().cpu() for k, v in evaluated_model.state_dict().items()},
                "vocabulary": vocabulary,
                "epoch": best_epoch,
                "val_mae": best_mae,
                "image_model": config.IMAGE_MODEL,
            }, config.SAVE_PATH)
        scheduler.step()
        if val_mae < config.STOP_VAL_MAE:
            print(f"Досрочная остановка: val MAE ниже {config.STOP_VAL_MAE:.2f} ккал.", flush=True)
            break
        if epoch - best_epoch >= config.PATIENCE:
            break
        if (time.perf_counter() - started) / 60 >= config.MAX_TRAIN_MINUTES:
            print("Достигнут лимит времени локального обучения.", flush=True)
            break

    print(f"Лучшая эпоха: {best_epoch}, val MAE: {best_mae:.2f} ккал.", flush=True)
    return pd.DataFrame(history, columns=["epoch", "train_mae", "val_mae", "seconds"])


def load_model(config: Config, device):
    checkpoint = torch.load(config.SAVE_PATH, map_location="cpu", weights_only=True)
    if checkpoint.get("image_model", config.IMAGE_MODEL) != config.IMAGE_MODEL:
        raise ValueError("Архитектура чекпойнта не совпадает с конфигом.")
    vocabulary = checkpoint["vocabulary"]
    model = MultimodalModel(config, len(vocabulary), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), vocabulary


def refine(config: Config):
    device = get_device(config)
    _, val_df, _ = split_data(load_data(config.DATA_DIR), config)
    model, vocabulary = load_model(config, device)
    tokenizer = AutoTokenizer.from_pretrained(config.TEXT_MODEL)
    val_loader = make_loader(val_df, vocabulary, tokenizer, config)
    baseline = mae(predict(model, val_loader, config, device, flip=True))
    del model

    candidate = replace(
        config, SAVE_PATH=CACHE / "refined.pt", INIT_PATH=config.SAVE_PATH,
        EPOCHS=config.REFINE_EPOCHS, LR_SCHEDULE_EPOCHS=config.REFINE_EPOCHS,
        IMAGE_LR=4e-5, TEXT_LR=8e-6,
        CLASSIFIER_LR=1.5e-4, EMA_DECAY=0.997, VAL_FLIP=True,
    )
    history = train(candidate)
    best = history.val_mae.min()
    if best < baseline:
        shutil.copyfile(candidate.SAVE_PATH, config.SAVE_PATH)
        print(f"Выбрано дообучение: validation MAE {best:.2f} против {baseline:.2f} ккал.")
    else:
        print(f"Оставлен исходный чекпойнт: validation MAE {baseline:.2f} против {best:.2f} ккал.")
    return history

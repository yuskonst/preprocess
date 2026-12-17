from functools import lru_cache, partial
from pathlib import Path

from .config import Config

import albumentations as A
import numpy as np
import pandas as pd
import timm
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


def load_data(data_dir: Path) -> pd.DataFrame:
    dishes = pd.read_csv(data_dir / "dish.csv")
    ingredients = pd.read_csv(data_dir / "ingredients.csv")
    if dishes["dish_id"].duplicated().any() or ingredients["id"].duplicated().any():
        raise ValueError("ID блюда или ингредиента повторяется")
    if set(dishes["split"]) != {"train", "test"}:
        raise ValueError
    target = dishes["total_calories"].to_numpy()
    if not np.isfinite(target).all() or (target < 0).any():
        raise ValueError

    ingredient_names = ingredients.set_index("id")["ingr"].to_dict()

    def decode(text):
        return tuple(ingredient_names[int(key.removeprefix("ingr_"))]
                     for key in text.split(";"))

    dishes["ingredient_names"] = dishes["ingredients"].map(decode)
    dishes["text"] = dishes["ingredient_names"].map(", ".join)
    dishes["image_path"] = dishes["dish_id"].map(
        lambda dish_id: data_dir / "images" / str(dish_id) / "rgb.png"
    )
    missing = dishes.loc[~dishes["image_path"].map(Path.is_file), "dish_id"]
    if not missing.empty:
        raise FileNotFoundError(f"Нет фото у {len(missing)} блюд; первое: {missing.iloc[0]}")
    return dishes


def split_data(dishes, config: Config):
    source_train = dishes.loc[dishes["split"].eq("train")]
    bins = pd.qcut(source_train["total_calories"], q=10, duplicates="drop")
    train_df, val_df = train_test_split(
        source_train, test_size=config.VAL_SIZE, random_state=config.SEED, stratify=bins,
    )
    test_df = dishes.loc[dishes["split"].eq("test")]
    return train_df, val_df, test_df


def build_vocabulary(train_df):
    names = {name for recipe in train_df["ingredient_names"] for name in recipe}
    return {name: index for index, name in enumerate(sorted(names))}


@lru_cache(maxsize=3500)
def read_image(path, size):
    with Image.open(path) as source: # Оставляем только область тарелки
        image = source.convert("RGB")
        image = image.crop((image.width // 6, 0, image.width, image.height))
        return np.asarray(
            image.resize((size, size), Image.Resampling.BILINEAR)
        )


def get_transforms(config: Config, training=False): # Применяем преобразования к фотографиям
    image_cfg = timm.get_pretrained_cfg(config.IMAGE_MODEL)
    augmentations = [
        A.HorizontalFlip(p=0.5),
        A.Affine(rotate=(-8, 8), p=0.3),
        A.RandomBrightnessContrast(brightness_limit=0.10, contrast_limit=0.10, p=0.35),
    ] if training else []
    return A.Compose([
        *augmentations,
        A.Normalize(mean=image_cfg.mean, std=image_cfg.std),
        ToTensorV2(),
    ], seed=config.SEED)


class MultimodalDataset(Dataset): # Конструктор датасета
    def __init__(self, df, vocabulary, config, training=False):
        self.df = df.reset_index(drop=True)
        self.size = config.IMAGE_SIZE
        self.transform = get_transforms(config, training)
        vectors = np.zeros((len(df), len(vocabulary)), dtype=np.float32)
        for i, recipe in enumerate(self.df["ingredient_names"]):
            for name in recipe:
                if name in vocabulary:
                    vectors[i, vocabulary[name]] = 1
        self.ingredients = torch.from_numpy(vectors)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = self.transform(image=read_image(row.image_path, self.size))["image"]
        return {
            "image": image,
            "text": row.text,
            "ingredients": self.ingredients[idx],
            "label": float(row.total_calories),
            "dish_id": row.dish_id,
        }


def collate_fn(batch, tokenizer, max_length): # Делаем батч из единичных примеров которые позвращает dataset
    tokenized = tokenizer(
        [item["text"] for item in batch],
        return_tensors="pt", padding=True, pad_to_multiple_of=16,
        truncation=True, max_length=max_length,
    )
    return {
        "input_ids": tokenized["input_ids"],
        "attention_mask": tokenized["attention_mask"],
        "image": torch.stack([item["image"] for item in batch]),
        "ingredients": torch.stack([item["ingredients"] for item in batch]),
        "label": torch.tensor([item["label"] for item in batch], dtype=torch.float32),
        "dish_id": [item["dish_id"] for item in batch],
    }


def make_loader(df, vocabulary, tokenizer, config: Config, training=False): # Делаем лоадер
    dataset = MultimodalDataset(df, vocabulary, config, training)
    return DataLoader(
        dataset, batch_size=config.BATCH_SIZE, shuffle=training,
        generator=torch.Generator().manual_seed(config.SEED),
        collate_fn=partial(collate_fn, tokenizer=tokenizer, max_length=config.MAX_LENGTH),
    )

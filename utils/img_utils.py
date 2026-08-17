from pathlib import Path
from typing import List

import torch
from PIL import Image
import matplotlib.pyplot as plt


def show_images(images: List[Image.Image]):
    """
    显示生成的图片
    """

    n = len(images)

    cols = min(3, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(3 * cols, 3 * rows)
    )

    # 只有一张图时，axes 不是 list
    if n == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for i, img in enumerate(images):
        axes[i].imshow(img, cmap="gray")
        axes[i].axis("off")

    # 如果最后一行没有填满
    for i in range(n, len(axes)):
        axes[i].axis("off")

    plt.tight_layout()
    plt.show()


def save_images(
    images: List[Image.Image],
    save_dir: str = "samples"
):
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    # 保存9张单独的图片
    for i, img in enumerate(images):
        img.save(save_path / f"sample_{i}.png")

    width, height = images[0].size

    grid = Image.new(
        "L",
        (width * 3, height * 3),
        color=255
    )

    for i, img in enumerate(images):
        row = i // 3
        col = i % 3

        grid.paste(
            img,
            (col * width, row * height)
        )

    # 保存集合图
    grid.save(save_path / "samples.png")

    print(
        f"Saved {len(images)} individual images "
        f"and 1 grid image to {save_path}"
    )
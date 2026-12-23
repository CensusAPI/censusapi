"""Experiment 1 (censusapi#58): LoRA fine-tune olmOCR-2-7B on CENSUS-HWR crops.

Dependency-light: transformers + peft + torch, no training framework. The
vision tower stays frozen (LoRA targets q/k/v/o/gate/up/down_proj, which only
exist in the LLM half of Qwen2.5-VL-architecture models). Border/margin
augmentation simulates censusapi's raw bordered cell crops so the model learns
our input distribution, not just CENSUS-HWR's tight word cuts (#24 spec).
"""
import json, os, random
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageEnhance
from torch.utils.data import Dataset
from transformers import (AutoProcessor, Qwen2_5_VLForConditionalGeneration,
                          Trainer, TrainingArguments)
from peft import LoraConfig, get_peft_model

MODEL_ID = os.environ.get("EXP1_MODEL", "allenai/olmOCR-2-7B-1025")
DATA_DIR = Path(os.environ.get("EXP1_DATA", os.path.expanduser("~/exp1/prepared")))
OUT_DIR = os.environ.get("EXP1_OUT", os.path.expanduser("~/exp1/runs/olmocr2-census-lora-1b"))
PROMPT = ("Transcribe the handwritten text in this image. "
          "Respond with only the transcription, nothing else.")

def cellify(img: Image.Image, rng: random.Random) -> Image.Image:
    """Simulate a raw bordered census cell around a tight word crop."""
    w, h = img.size
    mx, my = int(w * rng.uniform(0.05, 0.30)), int(h * rng.uniform(0.15, 0.60))
    bg = int(rng.uniform(180, 235))
    canvas = Image.new("L", (w + 2 * mx, h + 2 * my), color=bg)
    canvas.paste(img.convert("L"), (mx, my))
    d = ImageDraw.Draw(canvas)
    line = int(rng.uniform(30, 90))
    lw = rng.choice([1, 1, 2, 3])
    if rng.random() < 0.9:  # cell border / grid lines, sometimes clipped
        for x in (rng.randint(0, max(1, mx // 2)), canvas.width - 1 - rng.randint(0, max(1, mx // 2))):
            d.line([(x, 0), (x, canvas.height)], fill=line, width=lw)
        for y in (rng.randint(0, max(1, my // 2)), canvas.height - 1 - rng.randint(0, max(1, my // 2))):
            d.line([(0, y), (canvas.width, y)], fill=line, width=lw)
    if rng.random() < 0.4:  # microfilm contrast wobble
        canvas = ImageEnhance.Contrast(canvas).enhance(rng.uniform(0.6, 1.3))
    if rng.random() < 0.3:
        canvas = canvas.rotate(rng.uniform(-2.0, 2.0), expand=False, fillcolor=bg)
    return canvas.convert("RGB")

class CensusCrops(Dataset):
    def __init__(self, jsonl_path, augment=True, seed=40):
        self.rows = [json.loads(l) for l in open(jsonl_path)]
        self.augment = augment
        self.seed = seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        img = Image.open(row["image"]).convert("RGB")
        rng = random.Random(hash((self.seed, i)) & 0xFFFFFFFF)
        if self.augment and rng.random() < 0.35:
            img = cellify(img, rng)
        # keep tiny crops from degenerating below the processor's 28px patch grid
        w, h = img.size
        if min(w, h) < 56:
            s = 56.0 / min(w, h)
            img = img.resize((max(56, int(w * s)), max(56, int(h * s))))
        return {"image": img, "text": row["text"]}

@dataclass
class Collator:
    processor: object

    def __call__(self, batch):
        texts, prompts, images = [], [], []
        for ex in batch:
            user = [{"role": "user", "content": [{"type": "image"},
                                                 {"type": "text", "text": PROMPT}]}]
            full = user + [{"role": "assistant",
                            "content": [{"type": "text", "text": ex["text"]}]}]
            texts.append(self.processor.apply_chat_template(full, tokenize=False))
            prompts.append(self.processor.apply_chat_template(
                user, tokenize=False, add_generation_prompt=True))
            images.append(ex["image"])
        enc = self.processor(text=texts, images=images, return_tensors="pt", padding=True)
        penc = self.processor(text=prompts, images=images, return_tensors="pt", padding=True)
        labels = enc["input_ids"].clone()
        pad_id = self.processor.tokenizer.pad_token_id
        labels[labels == pad_id] = -100
        # mask the prompt span per sample (right-padded: prompt length = non-pad count)
        plens = (penc["input_ids"] != pad_id).sum(dim=1)
        for j, plen in enumerate(plens):
            labels[j, :plen] = -100
        enc["labels"] = labels
        return enc

def main():
    processor = AutoProcessor.from_pretrained(
        MODEL_ID, min_pixels=56 * 56, max_pixels=1024 * 1024)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.use_cache = False
    lora = LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    train_ds = CensusCrops(DATA_DIR / "train.jsonl", augment=True)
    val_ds = CensusCrops(DATA_DIR / "val.jsonl", augment=False)

    args = TrainingArguments(
        output_dir=OUT_DIR,
        num_train_epochs=2,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=500,
        save_steps=500,
        save_total_limit=2,
        dataloader_num_workers=8,
        remove_unused_columns=False,
        report_to=[],
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                      eval_dataset=val_ds, data_collator=Collator(processor))
    trainer.train(resume_from_checkpoint=any(Path(OUT_DIR).glob("checkpoint-*")))
    trainer.save_model(os.path.join(OUT_DIR, "final"))
    processor.save_pretrained(os.path.join(OUT_DIR, "final"))
    print("TRAINING COMPLETE:", OUT_DIR)

if __name__ == "__main__":
    main()

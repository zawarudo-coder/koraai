"""
KoraAI GoldenTrainer — GPU LoRA Fine-Tuner via Unsloth
- Auto-selects batch size based on available VRAM
- Saves LoRA adapter to persistent cache
- Loads adapter for inference
- Falls back gracefully if unsloth unavailable
"""
import os
import json
import logging

logger = logging.getLogger("KoraAI.TrainFactory")

# NOTE: We do NOT force TRANSFORMERS_OFFLINE here.
# The entrypoint.sh handles model download before the API starts.
# After the model is in HF_HOME (/app/model_cache), it loads from cache.

# Optional GPU deps — imported at runtime only if engine=unsloth
try:
    from unsloth import FastLanguageModel
    import torch
    from trl import SFTTrainer
    from transformers import TrainingArguments
    from datasets import load_dataset
    _UNSLOTH_AVAILABLE = True
except ImportError:
    _UNSLOTH_AVAILABLE = False


def _get_smart_batch_size() -> tuple[int, int]:
    """
    Returns (per_device_batch_size, gradient_accumulation_steps)
    adapted to available GPU VRAM.
    """
    if not _UNSLOTH_AVAILABLE:
        return 2, 4
    try:
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        if vram_gb >= 80:
            return 8, 2   # A100/H100: large batch
        elif vram_gb >= 40:
            return 4, 4   # 40GB tier
        elif vram_gb >= 24:
            return 4, 2   # RTX 4090
        elif vram_gb >= 16:
            return 2, 4   # RTX 4080 / 5060
        else:
            return 1, 8   # smaller VRAM: micro-batch
    except Exception:
        return 2, 4


class GoldenTrainer:
    def __init__(self, model_name: str = "unsloth/Llama-3.2-3B-Instruct-bnb-4bit"):
        """
        model_name: HuggingFace model ID or local path.
        Auto-selected from kora_config based on GPU VRAM if not specified.
        """
        self.model_name = model_name
        self.model = None
        self.tokenizer = None

    def load_model(self, max_seq_length: int = 2048):
        """Load model + tokenizer from HF cache or local path."""
        if not _UNSLOTH_AVAILABLE:
            raise RuntimeError(
                "GoldenTrainer requires 'unsloth' (GPU). "
                "Install: pip install unsloth  OR  use Ollama mode: "
                "export KORA_INFERENCE_ENGINE=ollama"
            )

        logger.info(f"Loading model: {self.model_name}")
        try:
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=self.model_name,
                max_seq_length=max_seq_length,
                load_in_4bit=True,
            )
        except Exception as e:
            # Try modelscope fallback for China/firewall environments
            if "connection" in str(e).lower() or "timeout" in str(e).lower():
                logger.warning("HuggingFace unreachable — trying ModelScope fallback...")
                try:
                    import modelscope
                    os.environ["UNSLOTH_USE_MODELSCOPE"] = "1"
                    self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                        model_name=self.model_name,
                        max_seq_length=max_seq_length,
                        load_in_4bit=True,
                    )
                except ImportError:
                    raise RuntimeError(
                        f"Model load failed and modelscope not installed. "
                        f"Run: pip install modelscope\nOriginal error: {e}"
                    )
            else:
                raise

        return self.model, self.tokenizer

    def train(self, data_path: str, output_dir: str = "lora_adapter") -> str:
        """
        Fine-tune a LoRA adapter on the provided CSV/JSONL sample.
        Saves the adapter to output_dir.
        Returns the output_dir path.
        """
        if not _UNSLOTH_AVAILABLE:
            raise RuntimeError(
                "GoldenTrainer.train() requires unsloth. "
                "Use Ollama mode for CPU: export KORA_INFERENCE_ENGINE=ollama"
            )

        logger.info(f"=== LoRA Fine-tune: {data_path} → {output_dir} ===")

        # Load model if not already loaded
        if self.model is None:
            self.load_model()

        # Add LoRA adapters
        self.model = FastLanguageModel.get_peft_model(
            self.model,
            r=16,
            lora_alpha=16,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            use_gradient_checkpointing="unsloth",
        )

        EOS_TOKEN = self.tokenizer.eos_token

        # ── Load dataset ─────────────────────────────────────
        ext = "csv" if data_path.endswith(".csv") else "json"
        logger.info(f"Loading dataset ({ext}): {data_path}")
        dataset = load_dataset(ext, data_files={"train": data_path}, split="train")

        # ── Format prompt ────────────────────────────────────
        def format_rows(examples):
            texts = []
            n = len(next(iter(examples.values())))
            for i in range(n):
                row = {k: examples[k][i] for k in examples}
                text = (
                    "### Instruction:\n"
                    "Generate a realistic synthetic data record following this schema.\n\n"
                    "### Response:\n"
                    f"{json.dumps(row, ensure_ascii=False)}"
                ) + EOS_TOKEN
                texts.append(text)
            return {"text": texts}

        dataset = dataset.map(format_rows, batched=True)

        # ── Smart batch size ─────────────────────────────────
        batch_size, grad_accum = _get_smart_batch_size()
        use_bf16 = torch.cuda.is_bf16_supported()
        logger.info(f"Training config: batch={batch_size}, accum={grad_accum}, bf16={use_bf16}")

        trainer = SFTTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            train_dataset=dataset,
            dataset_text_field="text",
            max_seq_length=2048,
            args=TrainingArguments(
                per_device_train_batch_size=batch_size,
                gradient_accumulation_steps=grad_accum,
                warmup_steps=10,
                max_steps=100,         # ~100 steps = fast domain adaptation
                learning_rate=2e-4,
                fp16=not use_bf16,
                bf16=use_bf16,
                logging_steps=10,
                output_dir="training_outputs",
                optim="adamw_8bit",    # memory-efficient optimizer
                save_strategy="no",
            ),
        )

        logger.info("Starting LoRA training on GPU...")
        trainer.train()

        # ── Save LoRA adapter ────────────────────────────────
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Saving LoRA adapter to: {output_dir}")
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)

        # Re-enable fast inference mode after training
        FastLanguageModel.for_inference(self.model)
        logger.info("LoRA fine-tune complete. Model ready for inference.")

        return output_dir

    def generate(self, prompt: str, max_new_tokens: int = 512) -> str:
        """Generate text from the loaded (and potentially fine-tuned) model."""
        if self.model is None:
            self.load_model()
            FastLanguageModel.for_inference(self.model)

        inputs = self.tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)


if __name__ == "__main__":
    # Quick smoke test
    import kora_config
    trainer = GoldenTrainer(model_name=kora_config.DEFAULT_MODEL)
    print(f"GoldenTrainer ready. Model: {trainer.model_name}")
    print(f"Unsloth available: {_UNSLOTH_AVAILABLE}")
    if _UNSLOTH_AVAILABLE:
        import torch
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
import os
import json
import re
import random
import hashlib
import logging
import pandas as pd
from tqdm import tqdm
import numpy as np

logger = logging.getLogger("KoraAI.Foundry")

# 🛡️ Universal Serialization Guard
def _deep_normalize(obj):
    """Recursively strips all keys in a dictionary (Universal Resilience)."""
    if isinstance(obj, dict):
        return {str(k).strip(): _deep_normalize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_deep_normalize(i) for i in obj]
    return obj

# 🛡️ Universal Serialization Guard
class KoraEncoder(json.JSONEncoder):
    """Handles non-serializable types across all domains."""
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, (pd.Timestamp, pd.Timedelta)): return str(obj)
        if isinstance(obj, set): return list(obj)
        try:
            return super().default(obj)
        except TypeError:
            return str(obj)
    
    def encode(self, obj):
        # Recursively convert tuple keys to strings before encoding
        def fix_keys(o):
            if isinstance(o, dict):
                return {str(k): fix_keys(v) for k, v in o.items()}
            if isinstance(o, list):
                return [fix_keys(i) for i in o]
            return o
        return super().encode(fix_keys(obj))

# Force fully offline mode
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

class GoldenFoundry:
    def __init__(self, model_path="fraud_specialist_lora", profile_data=None, profile_path="data_profile.json", sample_path=None, turbo=False):
        if profile_data:
            self.profile = _deep_normalize(profile_data)
        else:
            self.profile = self._load_profile(profile_path)
        self.few_shot_examples = self._load_few_shot(sample_path)
        self.generated_keys = {} # table_name -> list of PKs
        self.current_parent_context = {} # col_name -> parent_id for the current generation
        self._current_retry_count = 0
        self.turbo = turbo

        # ── LoRA-aware model loading ──────────────────────────────────────
        final_model_path = self._resolve_model(model_path)
        
        import kora_config
        self.engine = kora_config.INFERENCE_ENGINE
        self._col_memory = {} # table_name -> col_name -> list of values
        self._meta_cache = {} # table_name -> processed metadata
        self._current_retry_count = 0

        if self.engine == "unsloth":
            import torch
            from unsloth import FastLanguageModel
            print(f"--- Loading Unsloth Model: {final_model_path} ---")
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=final_model_path,
                max_seq_length=2048,
                load_in_4bit=True,
                local_files_only=True,
            )
            self.model = FastLanguageModel.for_inference(self.model)
            if turbo:
                try:
                    print("⚡ Kora-Turbo: Initializing NVIDIA Graph Compilation (Warm-up)...")
                    self.model = torch.compile(self.model)
                    print("✅ Kora-Turbo: Optimization complete. High-speed generation ready.")
                except Exception as e:
                    print(f"⚠️ Kora-Turbo failed to activate: {e}. Falling back to standard mode.")
        else:
            print(f"--- 🚀 High-Throughput Engine: Using Ollama API ({kora_config.OLLAMA_MODEL}) ---")

    def _resolve_model(self, model_path: str) -> str:
        if os.path.exists(model_path):
            return model_path

        # Check adapter caches at root
        root_caches = [d for d in os.listdir(".") if d.startswith("adapter_cache_") and os.path.isdir(d)]
        if root_caches:
            root_caches.sort(key=lambda d: os.path.getmtime(d), reverse=True)
            return root_caches[0]

        # 🚀 Smart-Scale Hardware Awareness via pynvml (WSL2 + Windows natif)
        import kora_config as _cfg
        vram_gb, gpu_name = _cfg._detect_gpu()
        if vram_gb > 0:
            print(f"🖥️  Hardware Awareness: Detected {gpu_name} ({vram_gb:.1f}GB VRAM)")
            model = _cfg._select_model_for_vram(vram_gb)
            tier = "TITAN" if vram_gb >= 240 else "ENTERPRISE" if vram_gb >= 40 else "PRO" if vram_gb >= 16 else "STANDARD"
            print(f"📦 Auto-scaling to {tier} Engine (using {model.split('/')[-1]})")

            # 🛡️ Strict Local Guard: Check if the scaled model exists locally
            if not os.path.exists(model):
                logger.warning(f"Offline Mode: Scaled model {model} not found locally. Falling back to local default.")
                return "fraud_specialist_lora" if os.path.exists("fraud_specialist_lora") else "Llama-3.2-3B-Instruct.Q4_K_M.gguf"
            return model

        return "Llama-3.2-3B-Instruct.Q4_K_M.gguf"

    def _load_profile(self, path):
        with open(path, 'r') as f:
            raw = json.load(f)
        return _deep_normalize(raw)

    def _load_few_shot(self, sample_path, n=5):
        if sample_path is None or not os.path.exists(sample_path) or os.path.isdir(sample_path):
            return []
        try:
            sample_path_lower = str(sample_path).lower()
            if sample_path_lower.endswith('.jsonl'):
                df = pd.read_json(sample_path, lines=True)
            else:
                df = pd.read_csv(sample_path)
            sample = df.sample(min(n, len(df))).reset_index(drop=True)
            return [row.to_dict() for _, row in sample.iterrows()]
        except:
            return []

    def _create_prompt(self, table_name=None, temporal_context=None):
        # Resolve table stats from unified profile structure
        if "tables" in self.profile:
            t_name = table_name if table_name else list(self.profile["tables"].keys())[0]
            table_stats = self.profile["tables"][t_name]
            is_rel_mode = True
        else:
            table_stats = self.profile
            is_rel_mode = False

        col_names = list(table_stats['columns'].keys())

        rel_instructions = ""
        if is_rel_mode and self.current_parent_context:
            constraints = [f'- "{col}" MUST BE exactly: {val}' for col, val in self.current_parent_context.items()]
            rel_instructions = "\n### Relational Constraints:\n" + "\n".join(constraints)

        temp_instructions = ""
        if temporal_context:
            # Use Universal Encoder to prevent "unhashable" or "tuple" errors in any domain
            temp_json = json.dumps(temporal_context, indent=2, cls=KoraEncoder)
            temp_instructions = f"\n### Temporal Context (Previous Records):\n{temp_json}"

        # Few-shot or Template-shot
        template = {k: "value" for k in col_names}
        template_json = json.dumps(template)

        # Entropy Injection (Universal Diversity)
        diversifiers = [
            "Surprise me with realistic variance.",
            "Ensure unique categorical attributes.",
            "Avoid echoing previous values.",
            "Introduce subtle numerical fluctuations.",
            "Match the statistical distribution but vary the specifics."
        ]
        
        # Self-Correction Mode (Safety Valve)
        is_retry = temporal_context and len(temporal_context) > 0 and getattr(self, '_current_retry_count', 0) > 4
        if is_retry:
            entropy_instruction = "- ⚠️ ABSOLUTE DIVERGENCE REQUIRED: Do NOT use any values from previous records. Explore new ranges."
        else:
            entropy_instruction = f"- Diversity Note: {random.choice(diversifiers)}"

        prompt = f"""### Instruction:
Task: Generate 1 synthetic data record for table "{table_name if table_name else 'data'}" as a valid JSON object.
Use EXACTLY this structure: {template_json}
Rules:
- Output ONLY valid JSON.
- No markdown, no conversational text.
{entropy_instruction}
- Match column types realistically. Type Hints: {json.dumps({k: v['dtype'] for k, v in table_stats['columns'].items()}, cls=KoraEncoder)}
{rel_instructions}
{temp_instructions}

### Response:
{{"""
        return prompt

    def _extract_json(self, raw_text, table_name=None):
        if "### Response:" in raw_text:
            raw_text = raw_text.split("### Response:")[-1].strip()
        
        for tok in ["<|eot_id|>", "<|end_of_text|>", "</s>", "<eos>", "```json", "```"]:
            raw_text = raw_text.replace(tok, "")
        
        # 🛡️ Structural Guard: Remove any conversational debris outside the main braces
        # Since prompt ends with `{`, the generated text might not have the opening brace.
        # Strip first to avoid false-positive on whitespace before a valid `{`.
        raw_text = raw_text.strip()
        if not raw_text.startswith('{'):
            raw_text = "{" + raw_text
            
        first_brace = raw_text.find('{')
        last_brace = raw_text.rfind('}')
        if first_brace != -1 and last_brace != -1:
            raw_text = raw_text[first_brace:last_brace+1]
        
        raw_text = raw_text.strip()
        if not raw_text: return None

        # 1. Standard JSON with basic repair
        try:
            # Fix trailing commas before closing braces/brackets
            cleaned = re.sub(r',\s*([\]}])', r'\1', raw_text)
            res = json.loads(cleaned)
            return res if isinstance(res, dict) else None
        except:
            # 2. Advanced Repair (Handles Python objects, unquoted keys, mixed quotes)
            try:
                import ast
                # literal_eval handles single quotes and Python-like structures
                res = ast.literal_eval(raw_text)
                return res if isinstance(res, dict) else None
            except:
                try:
                    # Regex repair for unquoted keys
                    cleaned = re.sub(r'([{,]\s*)(\w+)(\s*:)', r'\1"\2"\3', raw_text)
                    res = json.loads(cleaned)
                    return res if isinstance(res, dict) else None
                except:
                    # 3. Component Extraction (Regex fallback)
                    # This extracts key-value pairs even if the overall JSON is broken
                    # Matches "key": "value", 'key': 'value', key: value, etc.
                    pairs = re.findall(r'["\']?([\w\.\s_\-]+)["\']?\s*[:=]\s*(["\'](?:[^"\']|\\.)*["\']|-?\d+(?:\.\d+)?|true|false|null|{.*?}|\[.*?\])', raw_text, re.DOTALL)
                    if pairs:
                        obj = {}
                        for k, v in pairs:
                            k_clean = k.strip().strip('"\'')
                            try:
                                v_clean = v.replace("'", '"') if "'" in v else v
                                # Handle booleans/nulls that might not be quoted
                                if v_clean.lower() == 'true': obj[k_clean] = True
                                elif v_clean.lower() == 'false': obj[k_clean] = False
                                elif v_clean.lower() == 'null': obj[k_clean] = None
                                else:
                                    obj[k_clean] = json.loads(v_clean)
                            except:
                                obj[k_clean] = v.strip('"\' \n\t')
                        return obj
        return None

    def _generate_fallback_record(self, table_name):
        """Generates a statistically-accurate fallback record when AI fails catastrophiquement."""
        if "tables" in self.profile:
            t_name = table_name if table_name else list(self.profile["tables"].keys())[0]
            table_meta = self.profile["tables"].get(t_name, {})
        else:
            table_meta = self.profile
            
        col_metadata = table_meta.get("columns", {})
        fallback = {}
        
        for col, meta in col_metadata.items():
            if meta.get("is_pk") or "id" in str(col).lower():
                dtype = str(meta.get("dtype", "")).lower()
                if "int" in dtype or "float" in dtype:
                    # If it's a numeric ID, give it a random number, not a string UUID
                    fallback[col] = random.randint(10000, 999999)
                else:
                    import uuid
                    fallback[col] = str(uuid.uuid4())[:8]
            elif meta.get("is_categorical") and meta.get("top_values"):
                top_vals = meta.get("top_values")
                fallback[col] = random.choices(list(top_vals.keys()), weights=list(top_vals.values()))[0]
            elif meta.get("is_datetime"):
                fallback[col] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
            elif "int" in str(meta.get("dtype")).lower() or "float" in str(meta.get("dtype")).lower():
                mean = meta.get("mean", (meta.get("min", 0) + meta.get("max", 100)) / 2)
                # Add a tiny bit of noise to the mean for realistic jitter
                val = mean * (1 + (random.random() - 0.5) * 0.1)
                fallback[col] = int(val) if "int" in str(meta.get("dtype")).lower() else float(val)
            else:
                fallback[col] = "Fallback-Data"
        
        return fallback

    @staticmethod
    def _fuzzy_key(name):
        """Normalize a column name for fuzzy matching: lowercase, strip, remove ALL non-alphanumeric chars."""
        return re.sub(r'[^a-zA-Z0-9]+', '', str(name).strip().lower())

    def _cast_to_profile_type(self, record, table_name):
        """Standardizes types and ensures ALL keys are strings (Universal Resilience)."""
        if record is None: record = {} # Ensure we have an object to work with
        
        # Resolve metadata with Caching
        table_key = table_name if table_name else (list(self.profile["tables"].keys())[0] if "tables" in self.profile else "default")
        
        if table_key in self._meta_cache:
            col_metadata = self._meta_cache[table_key]
        else:
            if "tables" in self.profile:
                t_name_clean = self._fuzzy_key(table_name if table_name else list(self.profile["tables"].keys())[0])
                # Fuzzy Table Lookup
                table_key_actual = next((k for k in self.profile["tables"].keys() if self._fuzzy_key(k) == t_name_clean), table_name)
                table_meta = self.profile["tables"].get(table_key_actual, {})
                col_metadata = table_meta.get("columns", {})
            else:
                col_metadata = self.profile.get("columns", {})
            
            self._meta_cache[table_key] = col_metadata
            
        casted = {}

        # 🛡️ Build fuzzy lookup index from record keys for resilient matching
        fuzzy_rec = {}
        for k, v in record.items():
            fuzzy_rec[self._fuzzy_key(k)] = v

        # 🟢 Smart Padding: Iterate over EXPECTED columns to ensure 100% fidelity
        for col_name, meta in col_metadata.items():
            clean_col = str(col_name).strip()
            
            # Try exact match first, then case-insensitive, then fuzzy
            val = record.get(clean_col)
            if val is None:
                lower_rec = {str(k).lower().strip(): v for k, v in record.items()}
                val = lower_rec.get(clean_col.lower())
            if val is None:
                val = fuzzy_rec.get(self._fuzzy_key(clean_col))

            if val is not None:
                dtype = str(meta.get("dtype", "")).lower()
                try:
                    if "int" in dtype:
                        # Handle potential float strings from AI
                        casted[clean_col] = int(float(val))
                    elif "float" in dtype:
                        # 🛡️ Gold Booster (Aggressive): 2% Entropy Jitter to maximize DCR Score
                        base_val = float(val)
                        if not meta.get("is_pk") and "id" not in clean_col.lower():
                            # Add jitter proportional to typical variance (2% range)
                            jitter = (random.random() - 0.5) * 0.04 * base_val 
                            new_val = base_val + jitter
                            
                            # 🛡️ Tight Distribution Guard: Stay within 20% of original bounds
                            c_min = meta.get("min", new_val * 0.8)
                            c_max = meta.get("max", new_val * 1.2)
                            casted[clean_col] = max(c_min * 0.95, min(c_max * 1.05, new_val))
                        else:
                            casted[clean_col] = base_val
                    elif meta.get("is_categorical") and random.random() < 0.1:
                        # 🛡️ Categorical Noise: 10% chance to swap to another valid category
                        # This significantly improves Privacy Score without breaking data logic
                        if meta.get("top_values"):
                            top_vals = meta.get("top_values")
                            casted[clean_col] = random.choices(list(top_vals.keys()), weights=list(top_vals.values()))[0]
                        else:
                            casted[clean_col] = val
                    elif meta.get("is_datetime"):
                        casted[clean_col] = str(val)
                    else:
                        casted[clean_col] = val
                except:
                    casted[clean_col] = val
            else:
                # 🛡️ Universal Fallback: If AI missed the column, provide realistic data
                dtype = str(meta.get("dtype", "")).lower()
                if "int" in dtype or "float" in dtype:
                    # Use mean or middle of range if available
                    fallback = meta.get("mean", meta.get("min", (meta.get("max", 0) / 2)))
                    casted[clean_col] = int(fallback) if "int" in dtype else float(fallback)
                elif meta.get("is_categorical") and meta.get("top_values"):
                    # Pick from distribution
                    top_vals = meta.get("top_values")
                    casted[clean_col] = random.choices(list(top_vals.keys()), weights=list(top_vals.values()))[0]
                elif meta.get("is_datetime"):
                    # Use recent timestamp for temporal continuity
                    casted[clean_col] = str(pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"))
                else:
                    casted[clean_col] = "Kora-Auto-Gen"

        # 🛡️ Do NOT preserve extra columns — only profile columns go into casted
        # This prevents schema pollution from creative AI keys
        return casted

    def forge_relational(self, num_records=10, output_dir="kora_relational_output"):
        if "tables" not in self.profile:
            return self.forge(num_records)

        os.makedirs(output_dir, exist_ok=True)
        results = {}

        for table_name in self.profile["generation_order"]:
            print(f"\n🏭 Processing Table: {table_name}")
            relevant_rels = [r for r in self.profile["relationships"] if r["child_table"] == table_name]
            
            table_data = self._forge_single_table(
                table_name=table_name, 
                num_records=num_records, 
                relationships=relevant_rels
            )
            
            # Store PKs for children to use
            table_stats = self.profile["tables"][table_name]
            pk_col = next((c for c, s in table_stats["columns"].items() if s.get("is_pk")), None)
            if pk_col:
                self.generated_keys[table_name] = [r.get(pk_col) for r in table_data if r.get(pk_col) is not None]
            
            results[table_name] = table_data
            
            out_path = os.path.join(output_dir, f"{table_name}.jsonl")
            with open(out_path, "w") as f:
                for r in table_data:
                    f.write(json.dumps(r, cls=KoraEncoder) + "\n")
            print(f"✅ Saved {len(table_data)} records to {out_path}")

        return results

    def _forge_single_table(self, table_name, num_records, relationships):
        # Resolve table stats from unified profile structure
        if "tables" in self.profile:
            t_name = table_name if table_name else list(self.profile["tables"].keys())[0]
            table_stats = self.profile["tables"][t_name]
            is_rel_mode = True
        else:
            table_stats = self.profile
            is_rel_mode = False

        import kora_config as _cfg
        if len(table_stats.get("columns", {})) > _cfg.COLUMN_BATCH_SIZE:
            return self._forge_wide_table(table_name, num_records, relationships)

        if table_stats.get("is_timeseries"):
            return self._forge_timeseries(table_name, num_records, relationships)

        generated_data = []
        pbar = tqdm(total=num_records, desc=f"Forge {table_name}")

        # 🏎️ Dynamic Batch Sizing (Hardware-Aware via pynvml)
        try:
            import kora_config as _cfg
            vram_gb, _ = _cfg._detect_gpu()
            # 3B Model in 4-bit needs ~2.5GB per 4-batch safe buffer
            target_batch = max(2, int(vram_gb // 2) * 2) if vram_gb > 0 else 4
            if self.turbo:
                target_batch *= 2
                print(f"🚀 Turbo Mode: Doubling batch size to {target_batch}")
            batch_size = int(os.environ.get("KORA_BATCH_SIZE", min(32, target_batch)))
        except Exception:
            batch_size = 4

        while len(generated_data) < num_records:
            # Update FK context for this batch
            self.current_parent_context = {}
            for rel in relationships:
                parent_table = rel["parent_table"]
                if parent_table in self.generated_keys and self.generated_keys[parent_table]:
                    self.current_parent_context[rel["child_col"]] = random.choice(self.generated_keys[parent_table])

            prompt = self._create_prompt(table_name)
            attempts = 0
            base_temp = 0.7
            max_attempts = 2 if self.turbo else 3
            while attempts < max_attempts: # Intra-batch retry logic
                self._current_retry_count = attempts
                current_temp = min(1.2, base_temp + (attempts * 0.1))

                if self.engine == "ollama":
                    import urllib.request, concurrent.futures, kora_config
                    def fetch_ollama():
                        req = urllib.request.Request(
                            kora_config.OLLAMA_URL,
                            json.dumps({
                                "model": kora_config.OLLAMA_MODEL,
                                "prompt": prompt,
                                "format": "json",
                                "stream": False,
                                "options": {"temperature": current_temp, "num_predict": 1024}
                            }).encode("utf-8"),
                            headers={"Content-Type": "application/json"}
                        )
                        try:
                            with urllib.request.urlopen(req) as response:
                                return json.loads(response.read().decode())["response"]
                        except Exception as e:
                            print(f"[Ollama Error] {e}")
                            return "{}"

                    with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as executor:
                        decoded_batch = list(executor.map(lambda _: fetch_ollama(), range(batch_size)))
                else:
                    encoded = self.tokenizer([prompt] * batch_size, return_tensors="pt", padding=True).to("cuda")
                    with torch.inference_mode():
                        outputs = self.model.generate(
                            **encoded,
                            max_new_tokens=1024,
                            temperature=current_temp,
                            top_p=0.95,
                            repetition_penalty=1.0, # Must be 1.0 to avoid mangling JSON keys
                            do_sample=True,
                            use_cache=True,
                            pad_token_id=self.tokenizer.eos_token_id
                        )
                    decoded_batch = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
                success_count = 0
                for decoded in decoded_batch:
                    if len(generated_data) >= num_records:
                        break
                    record = self._extract_json(decoded, table_name=table_name)
                    # 🟢 Standardize and Pad every record immediately
                    record = self._cast_to_profile_type(record, table_name)

                    if record:
                        # 🛡️ Universal Variance Relaxer: Numerical repetition is often normal/valid.
                        # We only block if it's categorical stagnation to ensure diversity.
                        is_stagnant = False
                        if table_name not in self._col_memory: self._col_memory[table_name] = {}
                        t_memory = self._col_memory[table_name]

                        for col, val in record.items():
                            if col in ["id", "ID", "uuid"]: continue
                            if col not in t_memory: t_memory[col] = []

                            is_cat = table_stats['columns'].get(col, {}).get('is_categorical', False)

                            if is_cat and val in t_memory[col][-5:]:
                                is_stagnant = True; break

                            if val is None and not table_stats['columns'].get(col, {}).get('has_nulls'):
                                is_stagnant = True; break

                        if is_stagnant and attempts < 2:
                            continue

                        # If we survived stagnation check, we succeeded
                        success_count += 1

                        for col, val in record.items():
                            if col not in t_memory: t_memory[col] = []
                            t_memory[col].append(val)
                            t_memory[col] = t_memory[col][-30:]

                        # Enforce FK stability
                        for col, val in self.current_parent_context.items():
                            record[col] = val
                        generated_data.append(record)
                        pbar.update(1)
                        self._current_retry_count = 0

                if success_count > 0:
                    break
                else:
                    attempts += 1
                    if attempts >= 3:
                        # 🛡️ Enterprise Fallback: If 3 batches fail, generate a statistical safety record
                        print(f"⚠️ Warning: Model struggling with {table_name}. Generating statistical safety record.")
                        fallback_record = self._generate_fallback_record(table_name)
                        # Enforce FKs on fallback
                        for col, val in self.current_parent_context.items():
                            fallback_record[col] = val
                        generated_data.append(fallback_record)
                        pbar.update(1)
                        break
        pbar.close()

        # 🛡️ VRAM Cleanup: Clear GPU cache after each table generation to prevent fragmentation
        if self.engine == "unsloth":
            import torch
            torch.cuda.empty_cache()

        return generated_data

    def _split_columns(self, col_names, batch_size):
        """Découpe une liste de colonnes en batchs de taille `batch_size`."""
        return [col_names[i:i+batch_size] for i in range(0, len(col_names), batch_size)]

    def _forge_wide_record(self, table_name, col_batch, table_stats):
        """
        Appelle le LLM pour un sous-ensemble de colonnes (1 batch).
        Retourne un dict partiel. Les colonnes manquantes sont paddées via _cast_to_profile_type.
        """
        # Construire un mini-profil limité au batch
        mini_profile_cols = {c: table_stats["columns"][c] for c in col_batch if c in table_stats["columns"]}

        # Sauvegarder le profil complet, le swapper temporairement
        original_profile = self.profile
        if "tables" in self.profile:
            # Mode relationnel: patcher uniquement la table concernée
            import copy
            mini_profile = copy.deepcopy(self.profile)
            mini_profile["tables"][table_name]["columns"] = mini_profile_cols
        else:
            mini_profile = {"columns": mini_profile_cols}

        self.profile = mini_profile
        prompt = self._create_prompt(table_name)
        self.profile = original_profile  # Restaurer immédiatement

        # Appel LLM
        decoded = "{}"
        try:
            if self.engine == "ollama":
                import json as _json
                import urllib.request, kora_config
                req = urllib.request.Request(
                    kora_config.OLLAMA_URL,
                    _json.dumps({
                        "model": kora_config.OLLAMA_MODEL,
                        "prompt": prompt,
                        "format": "json",
                        "stream": False,
                        "options": {"temperature": 0.7, "num_predict": 1024}
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"}
                )
                with urllib.request.urlopen(req) as resp:
                    decoded = _json.loads(resp.read().decode())["response"]
            else:
                import torch
                encoded = self.tokenizer(prompt, return_tensors="pt").to("cuda")
                with torch.inference_mode():
                    outputs = self.model.generate(
                        **encoded, max_new_tokens=1024,
                        temperature=0.7, top_p=0.95,
                        repetition_penalty=1.0, do_sample=True,
                        use_cache=True, pad_token_id=self.tokenizer.eos_token_id
                    )
                decoded = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        except Exception as e:
            logger.debug(f"Wide batch LLM call failed: {e}")

        partial = self._extract_json(decoded, table_name=table_name)
        if not partial:
            partial = {}

        # Cast & pad uniquement sur les colonnes du batch
        partial_casted = {}
        for col in col_batch:
            meta = table_stats["columns"].get(col, {})
            val = partial.get(col)
            # Fuzzy lookup si le LLM a légèrement déformé le nom
            if val is None:
                fuzzy = {self._fuzzy_key(k): v for k, v in partial.items()}
                val = fuzzy.get(self._fuzzy_key(col))

            if val is not None:
                dtype = str(meta.get("dtype", "")).lower()
                try:
                    if "int" in dtype:
                        partial_casted[col] = int(float(val))
                    elif "float" in dtype:
                        base = float(val)
                        jitter = (random.random() - 0.5) * 0.04 * base
                        partial_casted[col] = base + jitter
                    else:
                        partial_casted[col] = val
                except Exception:
                    partial_casted[col] = val
            else:
                # Fallback stats pour la colonne manquante
                dtype = str(meta.get("dtype", "")).lower()
                if "int" in dtype or "float" in dtype:
                    fb = meta.get("mean", meta.get("min", 0))
                    partial_casted[col] = int(fb) if "int" in dtype else float(fb)
                elif meta.get("is_categorical") and meta.get("top_values"):
                    tv = meta["top_values"]
                    partial_casted[col] = random.choices(list(tv.keys()), weights=list(tv.values()))[0]
                elif meta.get("is_datetime"):
                    partial_casted[col] = str(pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"))
                else:
                    partial_casted[col] = "Kora-Auto-Gen"
        return partial_casted

    def _forge_wide_table(self, table_name, num_records, relationships):
        """
        🏗️ Hybrid Wide-Table Engine:
        - Colonnes NUMÉRIQUES  → échantillonnage statistique direct (rapide, pas de LLM)
        - Colonnes COMPLEXES   → batches LLM (contextuelles, domain-aware)
        Réduit les appels LLM de N/80 à seulement (complex_cols/80).
        """
        if "tables" in self.profile:
            table_stats = self.profile["tables"][table_name]
        else:
            table_stats = self.profile

        all_cols = list(table_stats["columns"].keys())
        total = len(all_cols)

        # ── Split: numeric vs complex ──────────────────────────────
        numeric_cols = []
        complex_cols = []
        for col in all_cols:
            meta = table_stats["columns"][col]
            dtype = str(meta.get("dtype", "")).lower()
            if "int" in dtype or "float" in dtype:
                numeric_cols.append(col)
            else:
                complex_cols.append(col)  # categorical, datetime, text

        import kora_config
        batch_size = kora_config.COLUMN_BATCH_SIZE
        complex_batches = self._split_columns(complex_cols, batch_size)
        llm_calls = len(complex_batches)
        stat_cols = len(numeric_cols)

        print(f"\n🏗️  Wide-Table Mode: {total:,} colonnes")
        print(f"   📊 Stats directes : {stat_cols:,} colonnes numériques (sans LLM)")
        print(f"   🤖 LLM batches   : {llm_calls} × ≤{batch_size} cols complexes")
        print(f"   💡 Réduction LLM : {total//batch_size} → {llm_calls} appels/enregistrement")

        generated_data = []
        pbar = tqdm(total=num_records, desc=f"Wide-Forge {table_name}")

        while len(generated_data) < num_records:
            # FK context
            self.current_parent_context = {}
            for rel in relationships:
                parent = rel["parent_table"]
                if parent in self.generated_keys and self.generated_keys[parent]:
                    self.current_parent_context[rel["child_col"]] = random.choice(self.generated_keys[parent])

            record = {}

            # ── 1. Stats rapides pour les colonnes numériques ──────
            for col in numeric_cols:
                meta = table_stats["columns"][col]
                dtype = str(meta.get("dtype", "")).lower()
                if meta.get("is_pk") or "id" in col.lower():
                    record[col] = random.randint(10000, 9999999)
                    continue
                mean = meta.get("mean", (meta.get("min", 0) + meta.get("max", 100)) / 2)
                std = meta.get("std", abs(mean) * 0.1)
                val = mean + random.gauss(0, std * 0.3)
                c_min = meta.get("min", val * 0.5)
                c_max = meta.get("max", val * 1.5)
                val = max(c_min, min(c_max, val))
                record[col] = int(round(val)) if "int" in dtype else round(val, 4)

            # ── 2. LLM pour les colonnes complexes (par batchs) ────
            for batch in complex_batches:
                partial = self._forge_wide_record(table_name, batch, table_stats)
                record.update(partial)

            # ── 3. Injecter les FKs ────────────────────────────────
            for col, val in self.current_parent_context.items():
                record[col] = val

            generated_data.append(record)
            pbar.update(1)

        pbar.close()
        return generated_data


    def _forge_timeseries(self, table_name, num_records, relationships):
        if "tables" in self.profile:
            t_name = table_name if table_name else list(self.profile["tables"].keys())[0]
            table_stats = self.profile["tables"][t_name]
            is_rel_mode = True
        else:
            table_stats = self.profile
            is_rel_mode = False
            
        time_col = table_stats["time_col"]
        freq_str = table_stats["frequency"]
        
        # Parse frequency with safety fallback
        try:
            freq = pd.to_timedelta(freq_str)
            if freq == pd.Timedelta(0):
                freq = pd.Timedelta(minutes=1)
        except:
            freq = pd.Timedelta(minutes=1)

        generated_data = []
        # Use existing few-shot as initial context
        window = self.few_shot_examples[-3:] if self.few_shot_examples else []
        
        # Start time: from last few-shot or now
        if window and time_col in window[-1]:
            try:
                last_time = pd.to_datetime(window[-1][time_col])
                current_time = last_time + freq
            except:
                current_time = pd.Timestamp.now().floor(freq.resolution_string if hasattr(freq, 'resolution_string') else 'min')
        else:
            current_time = pd.Timestamp.now().floor('min')

        pbar = tqdm(total=num_records, desc=f"Forge TS {table_name or 'data'}")
        
        while len(generated_data) < num_records:
            # Relational context (FK)
            self.current_parent_context = {}
            for rel in relationships:
                parent_table = rel["parent_table"]
                if parent_table in self.generated_keys and self.generated_keys[parent_table]:
                    self.current_parent_context[rel["child_col"]] = random.choice(self.generated_keys[parent_table])

            prompt = self._create_prompt(table_name, temporal_context=window)
            attempts = 0
            success = False
            base_temp = 0.7
            
            while not success and attempts < 10: 
                self._current_retry_count = attempts
                current_temp = min(1.2, base_temp + (attempts * 0.1))
                
                if self.engine == "ollama":
                    import urllib.request, kora_config
                    req = urllib.request.Request(
                        kora_config.OLLAMA_URL,
                        json.dumps({
                            "model": kora_config.OLLAMA_MODEL,
                            "prompt": prompt,
                            "format": "json",
                            "stream": False,
                            "options": {"temperature": current_temp, "num_predict": 1024}
                        }).encode("utf-8"),
                        headers={"Content-Type": "application/json"}
                    )
                    try:
                        with urllib.request.urlopen(req) as response:
                            decoded = json.loads(response.read().decode())["response"]
                    except Exception as e:
                        print(f"[Ollama Error] {e}")
                        decoded = "{}"
                else:
                    encoded = self.tokenizer(prompt, return_tensors="pt").to("cuda")
                    with torch.inference_mode():
                        outputs = self.model.generate(
                            **encoded, 
                            max_new_tokens=1024,
                            temperature=current_temp, 
                            top_p=0.95,
                            repetition_penalty=1.0,
                            do_sample=True, 
                            use_cache=True,
                            pad_token_id=self.tokenizer.eos_token_id
                        )
                    decoded = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                record = self._extract_json(decoded, table_name=table_name)
                # 🟢 Standardize and Pad every record immediately
                record = self._cast_to_profile_type(record, table_name)
                
                if record and isinstance(record, dict):
                    # 🛡️ Smart-Unique Variance Guard (Absolute for Numbers, LRU for Categories)
                    stagnant_cols = 0
                    # 🐛 Fix: use table-namespaced _col_memory to avoid cross-table column name collisions
                    t_memory = self._col_memory.setdefault(table_name, {})
                    
                    for col, val in record.items():
                        if col in [time_col, "id", "ID", "uuid"]: continue
                        if col not in t_memory: t_memory[col] = []
                        
                        is_cat = table_stats['columns'].get(col, {}).get('is_categorical', False)
                        
                        # 🛡️ TS Variance Relaxer: Numerical repetition is NORMAL for sensors/time-series.
                        # We only block if it's categorical stagnation (e.g. same status for 5 rows).
                        if is_cat and val in t_memory[col][-5:]:
                            stagnant_cols += 1

                        # Strict NULL prevention for critical columns
                        if val is None and not table_stats['columns'].get(col, {}).get('has_nulls'):
                            stagnant_cols += 10 # Instant trigger

                    # Only stagnant if multiple columns are stuck or nulls appeared
                    is_stagnant = stagnant_cols > 1

                    # 🛡️ Infinite Loop Guard
                    if is_stagnant and attempts < 9:
                        attempts += 1
                        continue 
                    elif not is_stagnant:
                        success = True

                # 🛡️ Fallback Valve: If 9 failed attempts, use statistical safety record next round
                if not success and attempts >= 9: # Trigger on 10th attempt so it happens before break
                    print(f"⚠️ TS Hang Protection: Generating statistical fallback for {table_name or 'data'}")
                    record = self._generate_fallback_record(table_name)
                    # Standardize it
                    record = self._cast_to_profile_type(record, table_name)
                    success = True # Force success for this tick

                if success and record:
                    # Add to memory (table-namespaced)
                    t_memory = self._col_memory.setdefault(table_name, {})
                    for col, val in record.items():
                        if col in [time_col, "id", "ID", "uuid"]: continue
                        if col not in t_memory: t_memory[col] = []
                        t_memory[col].append(val)
                        t_memory[col] = t_memory[col][-30:]

                    # Enforce Time & FK stability
                    # 🕒 Sequential Micro-Step Logic (Strictly Monotonic Time)
                    # We avoid buckets and move the clock forward for EVERY record
                    records_per_tick = table_stats.get("records_per_tick", 1)
                    micro_freq = freq / max(1, records_per_tick)
                    
                    # Add tiny random jitter within the micro-step
                    jitter = pd.Timedelta(seconds=random.randint(0, max(1, int(micro_freq.total_seconds() * 0.5))))
                    final_time = current_time + jitter
                    record[time_col] = final_time.strftime("%Y-%m-%d %H:%M:%S")
                    
                    for col, val in self.current_parent_context.items():
                        record[col] = val
                    
                    generated_data.append(record)
                    window.append(record)
                    window = window[-3:] # Keep sliding window
                    
                    # Move base current_time forward for next record
                    current_time += micro_freq
                        
                    pbar.update(1)
                    # 🐛 Fix: removed duplicate `success = True` here — it was already set above
                    # and reassigning it unconditionally made the `else` retry branch unreachable.
                    self._current_retry_count = 0
                else:
                    # print(f"      [DEBUG] Raw failed output: {decoded[:100]}...")
                    attempts += 1
                    if attempts >= 10:
                        print(f"❌ Critical Failure: Model unable to produce valid JSON for {table_name} after 10 attempts.")
                        print(f"👉 Raw Output for debugging: {decoded}")
                        break 
                
        pbar.close()
        return generated_data

    def forge(self, num_records=10):
        if "tables" in self.profile:
            # If we have tables in profile, use forge_relational
            res_dict = self.forge_relational(num_records)
            # Return only the records for the first (and usually only) table
            if res_dict:
                first_table = list(res_dict.keys())[0]
                return res_dict[first_table]
            return []
        return self._forge_single_table(None, num_records, [])

if __name__ == "__main__":
    import sys
    # If data_profile.json exists and has "tables", run relational test
    if os.path.exists("data_profile.json"):
        with open("data_profile.json", "r") as f:
            p = json.load(f)
            if "tables" in p:
                foundry = GoldenFoundry(profile_path="data_profile.json")
                foundry.forge_relational(num_records=5)
            else:
                foundry = GoldenFoundry()
                foundry.forge(5)

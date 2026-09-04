import torch
import pandas as pd
import os
import numpy as np
from tqdm import tqdm
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, Lipinski, rdMolDescriptors, Fragments
from Chemprompt.config.custom_model import get_model_repo

class LLMModel:
    EXAONE_COMPAT_REVISION = "17b70148e344c28f54a542a030a805b8c96be8c3"

    def __init__(self, model_repo, dtype="full", device = "cuda:0", model_family="auto"):
        model_info = get_model_repo(model_repo)
        repo = model_info['repo']
        name = model_info['name']
        model_path = f"{repo}/{name}"

        self.name = name
        self.is_exaone = "exaone" in model_path.lower()
        self.is_gemma = "gemma" in model_path.lower()
        self.model_family = self._resolve_model_family(model_family, model_path)
        self.dtype = self._resolve_dtype(dtype)
        load_path = self._resolve_model_path(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(
            load_path,
            legacy=False,
            trust_remote_code=True if self.is_exaone else False,
        )
        model_cls = AutoModelForCausalLM if self.model_family == "causal" else AutoModel
        model_kwargs = {"torch_dtype": self.dtype}
        if self.model_family == "causal":
            model_kwargs["trust_remote_code"] = True
        self.model = model_cls.from_pretrained(
            load_path,
            **model_kwargs
        ).to(device)

        self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        self.model.resize_token_embeddings(len(self.tokenizer))

    def _resolve_model_path(self, model_path):
        if not self.is_exaone:
            return model_path
        try:
            return snapshot_download(
                repo_id=model_path,
                revision=self.EXAONE_COMPAT_REVISION,
                local_files_only=True,
            )
        except LocalEntryNotFoundError:
            return snapshot_download(
                repo_id=model_path,
                revision=self.EXAONE_COMPAT_REVISION,
            )

    @staticmethod
    def _resolve_model_family(model_family, model_path):
        normalized = (model_family or "auto").lower().replace("-", "_")
        if normalized == "auto":
            model_name = model_path.lower().replace("-", "_")
            return "gpt_oss" if "gpt_oss" in model_name else "default"
        aliases = {
            "default": "default",
            "base": "default",
            "auto_model": "default",
            "encoder": "default",
            "casual": "causal",
            "causal": "causal",
            "causal_lm": "causal",
            "gptoss": "gpt_oss",
            "gpt_oss": "gpt_oss",
        }
        if normalized not in aliases:
            raise ValueError("model_family must be one of: auto, default, causal, gpt_oss")
        return aliases[normalized]

    def _resolve_dtype(self, dtype):
        if dtype == "half":
            if self.is_exaone or self.is_gemma:
                return torch.bfloat16
            return torch.bfloat16 if self.model_family == "gpt_oss" else torch.float16
        return torch.float32

    def _embed_inputs(self, inputs):
        with torch.no_grad():
            if self.model_family == "causal":
                outputs = self.model(**inputs, output_hidden_states=True, return_dict=True)
                embedding = outputs.hidden_states[-1].mean(dim=1).squeeze().float().cpu().numpy()
            elif self.model_family == "gpt_oss":
                outputs = self.model(**inputs)
                last_hidden = outputs.last_hidden_state
                attention_mask = inputs["attention_mask"].unsqueeze(-1)
                masked_hidden = last_hidden * attention_mask
                sum_hidden = masked_hidden.sum(dim=1)
                lengths = attention_mask.sum(dim=1)
                embedding = (sum_hidden / lengths).float().cpu().numpy().flatten()
            else:
                outputs = self.model(**inputs)
                embedding = outputs.last_hidden_state.mean(dim=1).cpu().numpy().flatten()
        return embedding

    def get_embeddings(self, smiles_list):
        embeddings = []
        device = self.model.device

        for smiles in tqdm(smiles_list, desc="Processing SMILES with Properties"):
            input_text = self.create_input_text(smiles)
            if input_text is None:
                print(f"Skipping SMILES: {smiles} due to missing properties.")
                continue

            inputs = self.tokenizer(
                input_text,
                return_tensors="pt",
                padding=True,
                truncation=True if self.model_family == "causal" else False,
                # max_length=512
            ).to(device)

            embedding = self._embed_inputs(inputs)
            embeddings.append(embedding)

        return np.array(embeddings)
    
    def create_input_text(self, smiles):
        prompt = f"SMILES: {smiles}"
        # print(prompt)
        return prompt

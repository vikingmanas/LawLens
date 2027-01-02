"""NyayaRAG paper-style CaseText + Statutes few-shot Llama inference.

The model is loaded lazily so PDF QA remains usable without the gated weights.
Configure HF_TOKEN and NYAYARAG_MODEL_ID; paper default is Llama 3.1 8B Instruct.
"""
from __future__ import annotations

import os
import re
from typing import Any

DEFAULT_MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"

PROMPT_TEMPLATE = '''You are a legal expert tasked with making a judgment about whether an appeal should be accepted or rejected based on the provided summary of the case and relevant statutes. Your task is to evaluate whether the appeal should be accepted (1) or rejected (0) based on the case proceedings and the applicable legal provisions provided below.

### Example 1:
Case proceedings: "The defendant was convicted for assaulting a police officer during a protest. The incident was recorded on CCTV footage."
Relevant statutes: "Section 96 of the Indian Penal Code (IPC) states that an act done in self-defense is not an offense if there is a reasonable apprehension of harm."
##PREDICTION: 0
##EXPLANATION: The appeal is rejected because while self-defense is a valid legal argument under Section 96 IPC, there is insufficient evidence to prove that the defendant's response was proportional or necessary to prevent harm.

### Example 2:
Case proceedings: "The defendant was accused of embezzling funds from a charity. An audit revealed the misappropriation of large sums of money."
Relevant statutes: "Section 405 of the IPC defines criminal breach of trust as dishonest misappropriation or conversion of entrusted property."
##PREDICTION: 1
##EXPLANATION: The appeal is accepted because, under Section 405 IPC, failing to account for entrusted funds constitutes a breach of trust, and the defendant could not provide a legitimate explanation for the missing money.

### Now, evaluate the following case:

Case proceedings: {case_text}

Relevant statutes: {statutes_text}

Provide your judgment by strictly following this format:
##PREDICTION: [Insert your prediction here]
##EXPLANATION: [Insert your reasoning here that led to your prediction.]
Strictly do not include anything outside this format. Do not generate placeholders. Provide only the final judgment and explanation.'''


class NyayaRAGPaperModel:
    def __init__(self) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Paper-faithful NyayaRAG inference requires torch and transformers.") from exc
        self.torch = torch
        self.model_id = os.getenv("NYAYARAG_MODEL_ID", DEFAULT_MODEL_ID)
        token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, token=token)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id, device_map="auto", torch_dtype="auto", token=token
        )
        self.model.eval()

    def predict(self, case_text: str, statutes_text: str) -> dict[str, Any]:
        prompt = PROMPT_TEMPLATE.format(case_text=case_text, statutes_text=statutes_text or "No cited statutes provided.")
        enc = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=6000)
        device = next(self.model.parameters()).device
        enc = {key: value.to(device) for key, value in enc.items()}
        with self.torch.inference_mode():
            out = self.model.generate(
                **enc, max_new_tokens=750, do_sample=True, temperature=0.2, top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        text = self.tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        match = re.search(r"##\s*PRED[A-Z_]*\s*:\s*([01])", text, flags=re.IGNORECASE)
        explanation = re.search(r"##\s*EXPLANATION\s*:\s*(.*)", text, flags=re.IGNORECASE | re.DOTALL)
        if not match:
            raise ValueError("NyayaRAG model did not return a parseable binary ##PREDICTION: 0/1 tag.")
        pred = int(match.group(1))
        return {
            "prediction": pred,
            "label": "Accepted" if pred else "Rejected",
            "explanation": explanation.group(1).strip() if explanation else text,
            "raw_output": text,
            "method": "NyayaRAG paper prompt: Llama 3.1 8B Instruct, CaseText + Statutes",
            "model_id": self.model_id,
        }

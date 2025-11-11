import os
import json
from typing import Literal
from tenacity import retry, stop_after_attempt, wait_exponential
from dotenv import load_dotenv

load_dotenv()

PROVIDER = Literal["openai", "anthropic", "hf"]

class LLMClient:
    def __init__(self, provider: PROVIDER = "openai", model: str = "gpt-4o-mini"):
        self.provider = provider
        self.model = model

        if provider == "openai":
            from openai import OpenAI
            self.client = OpenAI()

        elif provider == "anthropic":
            import anthropic
            self.client = anthropic.Anthropic()

        elif provider == "hf":
            from transformers import AutoTokenizer, AutoModelForCausalLM
            import torch

            self.tok = AutoTokenizer.from_pretrained(model)
            self.mdl = AutoModelForCausalLM.from_pretrained(
                model,
                torch_dtype=torch.float32,
                device_map="auto"
            )
            self.hf = True

        else:
            raise ValueError("Unsupported provider")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10), reraise=True)
    def chat(self, system: str, user: str) -> str:

        if self.provider == "openai":
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user}
                ],
                temperature=0.2
            )
            return resp.choices[0].message.content

        elif self.provider == "anthropic":
            msg = self.client.messages.create(
                model=self.model,
                max_tokens=512,
                temperature=0.2,
                system=system,
                messages=[{"role":"user","content":user}]
            )
            return "".join([c.text for c in msg.content if hasattr(c, "text")])

        elif self.provider == "hf":
            # constructing the prompt
            prompt = f"<|system|>\n{system}\n<|user|>\n{user}\n<|assistant|>\n"
            inputs = self.tok(prompt, return_tensors="pt").to(self.mdl.device)

            # generating the output
            out = self.mdl.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                temperature=0.2
            )

            text = self.tok.decode(out[0], skip_special_tokens=True)

            # extracting assistant part
            if "<|assistant|>" in text:
                text = text.split("<|assistant|>")[-1].strip()

            return text

        else:
            raise ValueError("Unsupported provider")

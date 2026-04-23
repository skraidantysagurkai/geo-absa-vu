import asyncio

import orjson
from src.configs import Configs
from src.llm.base import LLMRequest
from src.llm.lite_llm import LiteLLMConnector

from paths import ROOT_DIR
from src.prompts import ABSA_VERBATIM_SYSTEM_PROMPT

system_message = ABSA_VERBATIM_SYSTEM_PROMPT

if __name__ == "__main__":
    config = Configs()
    connector = LiteLLMConnector(config)

    with open(ROOT_DIR / "uni" / "10k_sample_annotated_texts.json") as f:
        annotated_texts = orjson.loads(f.read())

    annotated_texts = [text["text"] for text in annotated_texts]

    print(len(annotated_texts))

    requests = [
        LLMRequest(
            provider="litellm",
            model_name="or_microsoft/phi-4",
            system_prompt=system_message,
            user_prompt=entry,
            analyzer_response=False,
            temperature=0.5,
            metadata={
                "extra_body": {"provider": {"order": ["DeepInfra"], "allow_fallbacks": False}},
                "max_tokens": 1024,
            },
        )
        for entry in annotated_texts
    ]

    responses = asyncio.run(connector.run(requests))
    responses = [r[0] for r in responses]

    with open(ROOT_DIR / "uni" / "10k_sample_extracted_aspects_verbatim.json", "wb") as f:
        f.write(orjson.dumps(responses))

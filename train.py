import json
import os
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
import keras_hub


ROOT = Path(__file__).resolve().parent
MODEL = "hf://google/gemma-4-12B-it"
SEQUENCE_LENGTH = 512
LORA_RANK = 8
EPOCHS = 3


def load_data(path: Path) -> dict[str, list[str]]:
    prompts = []
    responses = []
    for line in path.read_text().splitlines():
        messages = json.loads(line)["messages"]
        if not messages or messages[-1]["role"] != "assistant":
            raise ValueError(f"{path} 中每条数据必须以 assistant 消息结尾")
        parts = []
        for message in messages[:-1]:
            role = "model" if message["role"] == "assistant" else message["role"]
            parts.append(f"<|turn>{role}\n{message['content'].strip()}<turn|>\n")
        parts.append("<|turn>model\n")
        prompts.append("".join(parts))
        responses.append(f"{messages[-1]['content'].strip()}<turn|>")
    if not prompts:
        raise ValueError(f"{path} 没有训练数据")
    return {"prompts": prompts, "responses": responses}


train_data = load_data(ROOT / "data/train.jsonl")
valid_data = load_data(ROOT / "data/valid.jsonl")

model = keras_hub.models.Gemma4CausalLM.from_preset(MODEL, dtype="bfloat16")
model.backbone.enable_lora(rank=LORA_RANK)
model.preprocessor.sequence_length = SEQUENCE_LENGTH

optimizer = keras.optimizers.AdamW(learning_rate=5e-5, weight_decay=0.01)
optimizer.exclude_from_weight_decay(var_names=["bias", "scale"])
model.compile(
    optimizer=optimizer,
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    weighted_metrics=[keras.metrics.SparseCategoricalAccuracy()],
)

model.fit(
    train_data,
    validation_data=valid_data,
    batch_size=1,
    epochs=EPOCHS,
)

adapter_path = ROOT / "adapters/gemma4-12b.lora.h5"
adapter_path.parent.mkdir(parents=True, exist_ok=True)
model.backbone.save_lora_weights(adapter_path)

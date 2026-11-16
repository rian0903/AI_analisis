import os
import sys

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import tensorflow as tf
from tensorflow import keras

model_path = "models/final_model.keras"
model = keras.models.load_model(model_path, compile=False)

lines = []
lines.append(f"# Model Summary: {model.name}\n")
lines.append(f"- **Total Parameters**: {model.count_params():,}")
trainable_count = sum(tf.size(w).numpy() for w in model.trainable_weights)
non_trainable_count = sum(tf.size(w).numpy() for w in model.non_trainable_weights)
lines.append(f"- **Trainable Parameters**: {trainable_count:,}")
lines.append(f"- **Non-trainable Parameters**: {non_trainable_count:,}\n")

lines.append("| Layer (type) | Output Shape | Param # | Connected to |")
lines.append("| :--- | :--- | :--- | :--- |")

for layer in model.layers:
    layer_type = layer.__class__.__name__
    name = layer.name
    try:
        out_shape = str(layer.output_shape)
    except Exception:
        out_shape = "Multiple"
    
    params = f"{layer.count_params():,}"
    
    inbound_names = []
    try:
        for node in layer.inbound_nodes:
            if hasattr(node, "parent_nodes"):
                inbound_names.extend([p.name for p in node.parent_nodes])
            elif hasattr(node, "inbound_layers"):
                inbound_names.extend([l.name for l in node.inbound_layers])
    except Exception:
        pass
    conn_str = ", ".join(inbound_names) if inbound_names else "-"
    
    lines.append(f"| `{name}` ({layer_type}) | `{out_shape}` | {params} | {conn_str} |")

base_model = None
for layer in model.layers:
    if "mobilenetv2" in layer.name.lower() and isinstance(layer, keras.Model):
        base_model = layer
        break

if base_model:
    lines.append(f"\n## Backbone: {base_model.name}\n")
    lines.append(f"- **Total Parameters**: {base_model.count_params():,}")
    bm_trainable = sum(tf.size(w).numpy() for w in base_model.trainable_weights)
    bm_non_trainable = sum(tf.size(w).numpy() for w in base_model.non_trainable_weights)
    lines.append(f"- **Trainable Parameters**: {bm_trainable:,}")
    lines.append(f"- **Non-trainable Parameters**: {bm_non_trainable:,}")
    lines.append(f"- **Number of layers in backbone**: {len(base_model.layers)}")

print("###MARKDOWN_START###")
print("\n".join(lines))
print("###MARKDOWN_END###")

print("###SUMMARY_START###")
model.summary(line_length=100)
print("###SUMMARY_END###")

# Terminal: pip uninstall torch sentence-transformers
# Terminal: pip install onnxruntime transformers numpy

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer, logging
import os

logging.set_verbosity_error()

current_file_dir = os.path.dirname(os.path.abspath(__file__))

model_dir = os.path.abspath(
    os.path.join(current_file_dir, "../../models/multilingual-e5-small-onnx")
)

print("Loading ultra-lightweight ONNX engine...")
tokenizer = AutoTokenizer.from_pretrained(model_dir)
session = ort.InferenceSession(
    f"{model_dir}/model.onnx", providers=["CPUExecutionProvider"]
)


def generate_embeddings(text):

    input_texts = [
        f"query: {text}",
    ]

    # 1. Tokenize directly to pure NumPy arrays (Zero PyTorch needed!)
    encoded = tokenizer(
        input_texts, padding=True, truncation=True, max_length=512, return_tensors="np"
    )

    # 2. Dynamically map to the exact inputs the ONNX graph expects
    onnx_inputs = {
        input_meta.name: encoded[input_meta.name]
        for input_meta in session.get_inputs()
        if input_meta.name in encoded
    }

    # 3. Run the C++ engine
    outputs = session.run(None, onnx_inputs)

    # 4. Extract the fused 'sentence_embedding'
    # We dynamically find the index so it never crashes
    output_names = [output.name for output in session.get_outputs()]
    sentence_embedding_idx = output_names.index("sentence_embedding")

    embeddings = outputs[sentence_embedding_idx]

    # 5. L2 Normalize the vectors (Critical for LanceDB cosine similarity)
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    print(
        f"Success! Generated {len(embeddings)} vectors with dimension size {len(embeddings[0])}!"
    )
    return embeddings

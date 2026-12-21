import json
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

torch.set_num_threads(max(1, min(4, (torch.get_num_threads() or 4))))

chunks_path = Path("artifacts/corpus_chunks.jsonl")
out_dir = Path("artifacts/dense_batches")
out_dir.mkdir(parents=True, exist_ok=True)

chunks = [json.loads(l) for l in chunks_path.read_text(encoding="utf-8").splitlines() if l.strip()]
model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
model.max_seq_length = 256

batch_size = 512
for start in range(0, len(chunks), batch_size):
    part_path = out_dir / f"emb_{start:05d}.npy"
    if part_path.exists():
        continue
    texts = [c["text"][:800] for c in chunks[start:start + batch_size]]
    embs = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    np.save(part_path, np.asarray(embs, dtype=np.float32))
    print(f"Saved {part_path.name} ({start + len(texts)}/{len(chunks)})")

parts = [np.load(p) for p in sorted(out_dir.glob("emb_*.npy"))]
full = np.vstack(parts)
np.save("artifacts/dense_chunk_embs.npy", full)
print("Final shape:", full.shape)

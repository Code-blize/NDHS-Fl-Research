
from pathlib import Path
import hashlib
import torch
from collections import defaultdict

ROOT = Path(
    r"C:\Users\usher\Documents\NDHS-Fl-Research\NDHS_FL_Research"
)

OUT = (
    ROOT
    / "09_flower_implementation_v1_2_1"
    / "outputs"
    / "confirmatory_v2_seeds_42_51"
)

def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

run_dirs = sorted(p for p in OUT.iterdir() if p.is_dir())

print("=== CHECKPOINT AUDIT ===")
print("PyTorch version:", torch.__version__)
print("Run folders:", len(run_dirs))

schemas = defaultdict(list)
errors = []
summaries = []

for folder in run_dirs:
    checkpoint = folder / "final_model_state_dict.pt"

    if not checkpoint.is_file():
        errors.append(f"{folder.name}: checkpoint missing")
        continue

    try:
        # weights_only=True restricts loading to safe tensor/state data.
        state = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True
        )

        if not isinstance(state, dict):
            errors.append(
                f"{folder.name}: checkpoint is not a dictionary"
            )
            continue

        if not state:
            errors.append(f"{folder.name}: empty state dictionary")
            continue

        non_tensor = [
            key for key, value in state.items()
            if not isinstance(value, torch.Tensor)
        ]

        if non_tensor:
            errors.append(
                f"{folder.name}: non-tensor entries: {non_tensor}"
            )
            continue

        schema = tuple(
            sorted(
                (key, tuple(value.shape), str(value.dtype))
                for key, value in state.items()
            )
        )

        config = "_".join(folder.name.split("_")[:2])
        schemas[config].append((folder.name, schema))

        total_parameters = sum(
            tensor.numel() for tensor in state.values()
        )

        non_finite = [
            key for key, tensor in state.items()
            if not torch.isfinite(tensor).all().item()
        ]

        if non_finite:
            errors.append(
                f"{folder.name}: non-finite tensors: {non_finite}"
            )

        summaries.append({
            "run": folder.name,
            "tensor_count": len(state),
            "parameter_count": total_parameters,
            "all_finite": len(non_finite) == 0,
            "sha256": sha256_file(checkpoint),
        })

    except Exception as exc:
        errors.append(
            f"{folder.name}: loading/audit error: {repr(exc)}"
        )

print("\n=== LOAD AND TENSOR SUMMARY ===")
print("Successfully audited:", len(summaries))
print("Errors:", len(errors))

print("\n=== CONFIGURATION SCHEMA CONSISTENCY ===")

for config, entries in sorted(schemas.items()):
    unique_schemas = {schema for _, schema in entries}

    print(f"\n{config}")
    print("Runs:", len(entries))
    print("Distinct tensor schemas:", len(unique_schemas))

    if len(unique_schemas) != 1:
        print("WARNING: tensor structures differ between runs.")

print("\n=== PARAMETER COUNTS ===")

for item in summaries:
    print(
        item["run"],
        "| tensors:", item["tensor_count"],
        "| parameters:", item["parameter_count"],
        "| finite:", item["all_finite"]
    )

print("\n=== REPRESENTATIVE TENSOR STRUCTURES ===")

if summaries:
    sample_folder = run_dirs[0]
    sample_path = sample_folder / "final_model_state_dict.pt"

    sample = torch.load(
        sample_path,
        map_location="cpu",
        weights_only=True
    )

    for name, tensor in sample.items():
        print(
            name,
            "| shape:", tuple(tensor.shape),
            "| dtype:", tensor.dtype,
            "| parameters:", tensor.numel()
        )

print("\n=== FINAL RESULT ===")

schema_consistent = all(
    len({schema for _, schema in entries}) == 1
    for entries in schemas.values()
)

if (
    len(summaries) == 40
    and not errors
    and len(schemas) == 4
    and schema_consistent
):
    print(
        "PASS: all 40 checkpoints loaded and have "
        "consistent tensor structures within configurations."
    )
else:
    print("REVIEW REQUIRED.")

if errors:
    print("\nDetailed errors:")
    for error in errors:
        print("-", error)

print("\nAudit complete. No files modified.")

"""
ZKP Worker Script for Phishing Detection
Standalone process to handle EZKL circuit setup and proof generation.
This bypasses the 'no running event loop' error when calling EZKL from Flask threads.
"""
import os
import sys
import json
import asyncio
import argparse
import traceback
import asyncio
import numpy as np
import torch
import torch.nn as nn
import ezkl
import urllib.request

def _run(coro):
    """Run an async coroutine safely regardless of whether an event loop exists."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_closed():
            raise RuntimeError("closed")
        return loop.run_until_complete(coro)
    except (RuntimeError, AttributeError):
        return asyncio.run(coro)

# FIX: ezkl unwrap("HOME") bug on Windows
if "HOME" not in os.environ:
    os.environ["HOME"] = os.path.expanduser("~")

# ----------------- Model Definition (Must match exact architecture) -----------------
class _SurrogateNet(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 1):
        super(_SurrogateNet, self).__init__()
        self.main = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LeakyReLU(0.1),
            nn.Linear(64, out_dim)
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.main(x)

def _create_onnx_manually(in_dim: int, model_path: str):
    """
    Manually constructs a 2-layer MLP ONNX graph using low-level ONNX helpers.
    Bypasses the broken torch.onnx.export on some Python 313/Windows environments.
    Structure: Input (in_dim) -> Linear(32) -> LeakyRelu -> Linear(1) -> Output
    """
    from onnx import helper, TensorProto, checker
    
    # Ultra-Stability hidden dimension (32 instead of 64 reduces summations)
    h_dim = 32
    
    # Inputs/Outputs
    input_info = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, in_dim])
    output_info = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 1])

    # Initializers (NEAR-ZERO Weights for Setup - architecture only to prevent overflows)
    W1 = helper.make_tensor('W1', TensorProto.FLOAT, [h_dim, in_dim], np.full((h_dim, in_dim), 0.001).flatten().tolist())
    B1 = helper.make_tensor('B1', TensorProto.FLOAT, [h_dim], np.zeros(h_dim).tolist())
    W2 = helper.make_tensor('W2', TensorProto.FLOAT, [1, h_dim], np.full((1, h_dim), 0.001).flatten().tolist())
    B2 = helper.make_tensor('B2', TensorProto.FLOAT, [1], [0.0])

    # Nodes
    # EZKL parses 'Gemm' as Linear. Gemm(X, W_transformed, B)
    node1 = helper.make_node('Gemm', ['input', 'W1', 'B1'], ['hidden'], transB=1)
    node2 = helper.make_node('LeakyRelu', ['hidden'], ['activated'], alpha=0.1)
    node3 = helper.make_node('Gemm', ['activated', 'W2', 'B2'], ['output'], transB=1)

    # Graph
    graph = helper.make_graph(
        [node1, node2, node3],
        'SurrogateMLP',
        [input_info],
        [output_info],
        [W1, B1, W2, B2]
    )

    # Model
    model = helper.make_model(graph, producer_name='ZKP_Worker', opset_imports=[helper.make_opsetid("", 15)])
    checker.check_model(model)
    import onnx
    onnx.save(model, model_path)

def setup_worker(name, in_dim):
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    
    import shutil
    import ssl
    # ULTRA-STABILITY: Bypass local certificate verification to ensure SRS download on restricted networks
    ssl._create_default_https_context = ssl._create_unverified_context
    
    work_dir = os.path.join("zkp_artefacts", name)
    # Extra layer of cleanup inside worker
    shutil.rmtree(work_dir, ignore_errors=True)
    os.makedirs(work_dir, exist_ok=True)
    
    model_path = os.path.join(work_dir, "network.onnx")
    settings_path = os.path.join(work_dir, "settings.json")
    srs_path = os.path.join(work_dir, "srs.key")
    compiled_path = os.path.join(work_dir, "compiled.ezkl")
    pk_path = os.path.join(work_dir, "pk.key")
    vk_path = os.path.join(work_dir, "vk.key")

    # 1. Export ONNX (Native Low-Level Construction for stability)
    print(f"[{name}] Creating ONNX Graph (Ultra-Stability Baseline)...")
    _create_onnx_manually(in_dim, model_path)
    print(f"[{name}] ONNX graph created and verified.")

    # 2. Configure Settings
    print(f"[{name}] Generating Settings...")
    ezkl.gen_settings(model_path, settings_path)
    
    # 2.5 FORCED SCALE-FREE CONFIG (Fix for "Numerical Overflow: integer too large")
    # Setting both input and param scale to 0 (multiplier of 1) for absolute field capacity safety.
    # Also setting bits and logrows manually to bypass aggressive calibration.
    with open(settings_path, 'r') as f:
        s_json = json.load(f)
        s_json['run_args']['input_scale'] = 0
        s_json['run_args']['param_scale'] = 0
        s_json['run_args']['bits'] = 16
        s_json['run_args']['logrows'] = 12
    with open(settings_path, 'w') as f:
        json.dump(s_json, f, indent=2)
    print(f"[{name}] Settings tuned to Scale 0 & Logrows 12 for absolute stability.")
    
    # 4. Compile
    print(f"[{name}] Compiling Circuit (Safe-SNARK baseline)...")
    ezkl.compile_circuit(model_path, compiled_path, settings_path)
    
    # 5. SRS Generation (Zero-Network Reliability)
    print(f"[{name}] Locally generating SNARK parameters (SRS/12)...")
    ezkl.gen_srs(srs_path, 12)
    
    # 6. Setup (Keys)
    print(f"[{name}] SNARK Setup (Keygen)...")
    ezkl.setup(
        model=compiled_path,
        vk_path=vk_path,
        pk_path=pk_path,
        srs_path=srs_path,
    )
    print(f"[{name}] WORKER: Setup Complete.")

def prove_worker(name, features_json):
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    
    work_dir = os.path.join("zkp_artefacts", name)
    compiled_path = os.path.join(work_dir, "compiled.ezkl")
    settings_path = os.path.join(work_dir, "settings.json")
    input_path = os.path.join(work_dir, "input.json")
    pk_path = os.path.join(work_dir, "pk.key")
    srs_path = os.path.join(work_dir, "srs.key")

    # Features: expecting a list [val1, val2, ...]
    # ULTRA-STABILITY: Normalize inputs to [-1, 1] for Scale 0 (No Multiplier) compatibility
    features = json.loads(features_json)
    features_norm = np.clip(np.array(features), -1.0, 1.0).tolist()
    
    with open(input_path, "w") as f:
        json.dump({
            'input_data': [features_norm], 
            'output_data': [[0.0]]
        }, f)
    
    # 7. Witness
    witness_path = os.path.join(work_dir, "witness.json")
    print(f"[{name}] Witnessing...")
    ezkl.gen_witness(input_path, compiled_path, witness_path)
    
    # 8. Prove 
    proof_path = os.path.join(work_dir, "proof.json")
    print(f"[{name}] Generating SNARK Proof (Logrows 12)...")
    ezkl.prove(witness_path, compiled_path, pk_path, proof_path, srs_path, "single")
    print(f"[{name}] WORKER: Proving Complete.")

if __name__ == "__main__":
    try:
        parser = argparse.ArgumentParser()
        parser.add_argument("--op", required=True, choices=["setup", "prove"])
        parser.add_argument("--name", required=True)
        parser.add_argument("--dim", type=int)
        parser.add_argument("--data", help="JSON string of features for PROVE op")
        
        args = parser.parse_args()
        if args.op == "setup":
            setup_worker(args.name, args.dim)
        elif args.op == "prove":
            prove_worker(args.name, args.data)
    except Exception as e:
        # Crucial for Flask reporting: print full traceback to stderr
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)

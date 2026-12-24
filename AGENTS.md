# AGENTS.md — RinKaname/project-001

> Migrated from Google Jules memories for Google Antigravity.

## Workflow & Preferences

- Before making code changes, enter deep planning mode: ask clarifying questions to confirm assumptions and requirements (avoiding questions whose answers can be derived directly from the codebase). Create an execution plan only after requirements are clear; once approved, execute autonomously without asking for further confirmation unless blocked.

## Build, Run & Test

- When adapting Python code for QuantConnect's LEAN engine, adhere closely to their specific C# interop syntax: constants like Resolution.DAILY must be fully capitalized, and Python variable names must not shadow native C# properties/methods (e.g., avoiding names like self.window to prevent 'Cannot assign to a method' execution errors).
- The execution harness employs a 175-minute smart-stopping mechanism to ensure training and zero-shot proxy benchmarking evaluations complete within the strict 3-hour Kaggle runtime limit.
- The project's execution artifact must be formatted as a single Kaggle Notebook with a strict 6-cell structure: Environment & Strict Determinism, Data Ingestion, Zero-Base Initialization, Custom Optimizer, 3-Hour Training Loop, and Automated Benchmarking.

## Architecture & Project Notes

- For personal zero-gradient experiments (Image Generation and Finance) outside the strict hackathon rules, the user utilizes Kaggle's T4x2 environment to access 32GB VRAM for larger models and batch sizes.
- In Predictive Coding image architectures, convolutions without autograd are achieved using F.unfold for patch extraction followed by Hebbian weight updates.
- The repository primarily focuses on 'The Post-Backprop Challenge' (zero-gradient LLMs) but has expanded to include personal experiments in zero-autograd time-series forecasting and image generation.
- Predictive Coding image generation supports unconditional mode (injecting random noise into the top layer) and conditional mode (injecting text/tag embeddings into the top layer to guide spatial relaxation).
- The project includes a QuantConnect-compatible baseline script (predictive_coding_quantconnect.py). It adapts the zero-autograd architecture for an event-driven engine (QCAlgorithm) using RollingWindow for sequence history and applies a Sigmoid filter instead of Softmax to output single-asset dynamic portfolio weights (0.0 to 1.0) compatible with SetHoldings.
- To prevent 'NaN poisoning' in zero-autograd matrix multiplications during Quantiacs backtests (where historical data often contains NaNs for unlisted assets), data arrays must be scrubbed using .ffill('time').fillna(0) prior to network ingestion.
- To prevent look-ahead bias in time-series forecasting, the project uses rolling window normalization, scaling inputs strictly by the local sequence window's min and max rather than global dataset values.
- The time-series predictive coding model achieves an optimal efficiency-to-accuracy ratio ('Goldilocks Zone') with a hidden size of 128 (~33,000 parameters), preventing underfitting while allowing for rapid convergence.
- The project includes a Quantiacs-compatible baseline script (predictive_coding_quantiacs.py) that implements a stateful online learning strategy for algorithmic trading. It utilizes qnt and xarray for multi-asset continuous data and applies a Softmax filter to output Long-Only portfolio allocations.
- In the codebase's Predictive Coding architecture, eta_x functions as the learning rate for the neuron states (activations) during the inference relaxation loop to minimize prediction errors, while eta_w functions as the learning rate for the synaptic weights.
- The architecture uses squared error (System Energy) for continuous state prediction in lower layers, but uses Cross-Entropy for final Language Modeling head to properly penalize categorical word prediction probability distributions.
- The time-series predictive coding models require drastically fewer parameters than LLMs (e.g., ~2,000 parameters taking < 10KB memory) because they bypass massive token embeddings and softmax output heads, operating directly on continuous numerical features.
- To prevent NaN explosions and frozen embeddings in the zero-autograd architectures, the models use a Hebbian Soft-WTA Expert Bank with Oja's rule and strict mathematical guardrails: nn.LayerNorm on layer outputs, F.normalize on both Hebbian outer product vectors and inference loop states, biological weight decay on projection heads, and gradient clipping.
- The project includes an experimental time-series forecasting implementation (predictive_coding_finance.py) that adapts the zero-autograd Predictive Coding architecture for continuous data (e.g., yfinance stock data). It replaces the tokenizer with direct numerical inputs and swaps Cross-Entropy for Mean Squared Error (MSE) in a continuous 1D prediction head.
- To optimize the inference relaxation loop (t_infer) and prevent Out-Of-Memory (OOM) errors from repeated tensor allocations, the model uses Double Buffering (pre-allocating next_states buffers and swapping references) instead of repeatedly cloning state tensors.
- For efficient debugging and resource optimization prototyping, the project maintains a 125M parameter GPT-2 Small equivalent configuration in predictive_coding_gpt2_efficient.py. It leverages hidden_size=1536 and num_layers=20, along with weight tying and bfloat16 precision, to achieve extreme memory efficiency without autograd.
- In the project's Predictive Coding architecture, text generation (inference) operates strictly via an autoregressive bottom-up forward sweep to predict logits, bypassing the top-down prediction error and state inference relaxation loops used exclusively during training.
- The user prefers detailed, granular parameter summaries (showing individual matrix names, shapes, element counts per layer, memory footprint in MB/GB, and data types) for architectural debugging.
- The project implements custom Selective State Space Models (SSMs) with Mixture of Experts (MoE) blocks in pure PyTorch, trained via Hebbian Soft-WTA logic and Oja's rule using raw tensor operations (e.g., explicit torch.matmul for Hebbian updates) to strictly bypass torch.autograd and the global chain rule. It uses weight tying (sharing embedding weights with local predictive heads) to prevent parameter bloat.
- To fit the ~4.4 Billion parameter model (d_model=4096, num_layers=8) within the Kaggle T4 GPU's 16GB VRAM constraint and avoid Out-Of-Memory (OOM) errors, the model must be instantiated using bfloat16 precision.
- Spiking Neural Networks (SNN) frameworks like snnTorch cannot be used because they rely on surrogate gradients and hidden PyTorch autograd wrappers, which violate the hackathon's strict zero-autograd rules.
- The project uses a custom from-scratch ByteTokenizer (vocab_size=256) to comply with the hackathon's 'Zero Pretrained Assets' rule, avoiding any external tokenizer downloads.
- Hugging Face datasets >= 3.0 blocks custom scripts entirely. To load datasets like RedPajama, target the underlying JSONL/Parquet files directly or use a script-free equivalent like 'DKYoon/SlimPajama-6B'.
- For 'The Post-Backprop Challenge', only exact dataset versions whitelisted by the host (e.g., togethercomputer/RedPajama-Data-1T) are permitted; custom datasets, external data uploads, or modified tuning data will trigger instant disqualification.
- The user prefers to have mathematical foundations and proofs documented (e.g., in a Markdown file) prior to implementing code for complex algorithms.
- The user's local development environment is CPU-based, requiring developed logic to be CPU-compatible.

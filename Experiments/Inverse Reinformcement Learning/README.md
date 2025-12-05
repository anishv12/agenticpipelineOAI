# Inverse Reinforcement Learning (IRL) Pipeline for Agent Transcripts

This repository implements a Maximum Entropy Inverse Reinforcement Learning (IRL) pipeline designed to analyze customer service agent transcripts and recover the implicit reward (preference) function that best explains agent behavior.

--

**Table of contents**

- Project overview
- Architecture & data flow
- Input data format
- Key components and function reference
- IRL algorithm & math (detailed)
- Installation and environment setup
- Running the pipeline

--

## Project overview

Goal: Given observed agent trajectories (a sequence of (state, action) pairs extracted from conversation transcripts), learn a weight vector w that defines a reward $R(a) = w^T \phi(a)$ over a small fixed action set. The learned weights explain which action features agents prefer in the corpus.

Key assumptions:
- Actions are discrete and map to fixed 4-dimensional feature vectors.
- Agents act stochastically according to a Boltzmann (softmax) policy $P(a|s) \propto \exp(w^T \phi(a))$.
- Observed feature counts from expert trajectories should match expected feature counts under the inferred policy.

Why maximum entropy IRL? It finds the simplest (maximum entropy) stochastic policy consistent with observed feature expectations, which helps avoid overfitting when trajectories are noisy.

--

## Architecture & data flow

1. Raw transcripts (JSON) → 2. Speaker normalization → 3. LLM-based parsing (Gemini) → 4. (State,Action) trajectory extraction → 5. Feature mapping (ACTION_FEATURE_MAP) → 6. IRL solver → 7. Output: learned weight vector + diagnostics

Diagram (logical):

Raw JSON -> `normalize_speakers()` -> Clean conversation -> `parse_transcripts_with_gemini()` -> Trajectories -> `solve_irl()` -> learned weights

--

## Input data format

Expected input file structure (JSON list):

```
[
	{
		"conversation": [
			{"speaker": "Agent", "text": "Hello, thanks for calling. How can I help?"},
			{"speaker": "Customer", "text": "My internet is down."},
			{"speaker": "Agent", "text": "I'm sorry for the trouble — let's try restarting your router."},
			...
		]
	},
	...
]
```

Minimal example used by internal parsing:

```
{
	"conversation": [
		{"speaker": "Agent", "text": "Hello — thanks for reaching out."},
		{"speaker": "Customer", "text": "My service is not working."},
		{"speaker": "Agent", "text": "I apologize for the inconvenience."},
		{"speaker": "Agent", "text": "I can offer you a 10% promo while we investigate."}
	]
}
```
--

## The action set and feature mapping

Action set used by the LLM parser (and the rest of the pipeline):

- `Standard_Greeting` (Baseline: maps to zero vector `[0,0,0,0]`)
- `Empathy_Apology` (Feature index 0)
- `Explain_Policy_Rigid` (Feature index 1)
- `Offer_Promo_Discount` (Feature index 2)
- `Tech_Resolution` (Feature index 3)

> **Note:** Because `Standard_Greeting` is the baseline (zero vector), the learned weights for other actions represent how much an agent prefers them *relative* to a standard greeting.

The code uses a fixed mapping ACTION_FEATURE_MAP: each action maps to a 4-dimensional feature vector phi(a) (one-hot or multi-hot, depending on design). Example mapping (pseudocode):

```
ACTION_FEATURE_MAP = {
	"Empathy_Apology":      np.array([1,0,0,0]),
	"Explain_Policy_Rigid": np.array([0,1,0,0]),
	"Offer_Promo_Discount": np.array([0,0,1,0]),
	"Tech_Resolution":      np.array([0,0,0,1]),
	"Standard_Greeting":    np.array([0,0,0,0])  # greeting may not carry a feature
}
```

Customize this mapping only if you also update model evaluation and the IRL solver accordingly.

--

## Key components and function reference

- `normalize_speakers(conversation)`
	- Input: `conversation`: a list of dicts {"speaker":..., "text":...}
	- Purpose: Standardizes speaker values to `Agent` or `Customer` using simple heuristics (case-insensitive matching of keywords like `agent`, `rep`, `csr`, `customer`, `caller`, `user`).
	- Returns: new conversation list with normalized `speaker` fields.

- `parse_transcripts_with_gemini(data, gemini_client, prompt_template, action_list)`
	- Input: raw or normalized transcript JSON; a configured Gemini client or wrapper; prompt text or template; allowed `action_list` (the five actions above).
	- Purpose: Uses Google Gemini LLM to map Agent utterances into the pre-defined action labels (from `action_list`). The prompt must constrain the model to only choose from the provided list and to output in a strict JSON format.
	- Output: For each conversation, a trajectory: a list of `(state, action)` pairs. States are typically derived from the customer message(s) immediately prior to an agent action (or encoded as contextual metadata). In this repo states are abstracted away and we primarily use action sequences and features.

- `convert_actions_to_feature_arrays(actions, ACTION_FEATURE_MAP)`
	- Converts an action sequence into a sequence of $\phi(a)$ vectors (NumPy arrays). The solver expects a list of trajectories where each trajectory is an array of feature vectors (shape: N x 4 or list of 1D arrays of length 4).

- `solve_irl(trajectories, lambda_reg=1.0, maxiter=200, init_w=None)`
	- Input: `trajectories`: list of trajectories (each a sequence of 4-dim arrays), regularization weight `lambda_reg` (L2), `maxiter`, optional `init_w`.
	- Algorithm: Maximum Entropy IRL using a gradient-based minimizer (`scipy.optimize.minimize`, BFGS or L-BFGS-B). The loss is

	    $$L(\theta) = ||\Phi_{expert} - \Phi_{model}(\theta)||^2 + \lambda ||\theta||^2$$

		where Phi_expert = average feature counts from expert trajectories, and Phi_model(theta) = expected feature counts under the softmax policy induced by theta.

	- Policy computation: Given theta, compute $$P(a) \propto \exp(\theta^T \phi(a))$$ (softmax over the action set per state). For our stateless approximation, we treat each observed decision point independently (only action features matter).

	- Output: learned weight vector `theta_hat` (shape (4,)), plus diagnostics (final loss, expert vs model feature counts, number of iterations, convergence status).

--

## IRL algorithm & math (detailed)

Notation:
- Let **A** be the finite set of actions.
- $\phi(a) \in \mathbb{R}^d$ is the feature vector for action a (d=4 here).
- $\theta \in \mathbb{R}^d$ is the weight vector we want to learn.
- $M$ is the total number of observed agent decisions (steps) in the dataset.

Softmax policy:

$$P_\theta(a) = \frac{\exp(\theta^T \phi(a))}{\sum_{a' \in A} \exp(\theta^T \phi(a'))}$$

Expected feature counts under theta (stateless per-decision approximation):

$$\Phi_{model}(\theta) = \sum_{a \in A} P_\theta(a) \phi(a)$$

Expert (empirical) feature counts:

$$\Phi_{expert} = \frac{1}{M} \sum_{traj} \sum_{step} \phi(a_{step})$$

Loss:

$$L(\theta) = ||\Phi_{expert} - \Phi_{model}(\theta)||^2 + \lambda ||\theta||^2$$

Gradient (for optimizer): standard gradient of squared error plus 2*lambda*theta. The code computes numerical or analytical gradients and feeds them into `scipy.optimize.minimize`.

Remarks:
- This formulation is a stateless (per-decision) simplification of full trajectory IRL. It is appropriate when states are implicit or when actions' desirability depends primarily on action features rather than complex long-term dynamics. If you need full trajectory-based IRL (with transitions and states), the objective and partition function grow more complex and require dynamic programming.

--

## Installation and environment setup

These commands assume Windows PowerShell (the project includes an example `myenv` virtualenv but you may prefer to create your own environment).
`
1) Create a new venv and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install numpy pandas scipy google-generative-ai
```

Note: `google-generative-ai` is the Python package for Gemini interaction (or use your internal wrapper if present).

2) Gemini credentials (environment variables)

Set your Google Cloud/Generative AI API key in an environment variable used by your Gemini client wrapper. Example (PowerShell):

```powershell
$env:GOOGLE_API_KEY = "YOUR_API_KEY"
# or follow the authentication method required by your gemini client (service account JSON path, etc.)
```

3) Optional: create `requirements.txt` for reproducibility:

```
numpy
pandas
scipy
google-generative-ai

# Add any other project-specific libs you see in the codebase
```

--

## Running the pipeline

Basic run (after activating venv):

```powershell
python .\main.py
```

If `main.py` is structured to accept input and output paths, run with arguments (examples are project-specific):

```powershell
python .\main.py --input data/transcripts.json --output results/irl_weights.json
```

Python usage snippet (programmatic):

```python
from your_module import normalize_speakers, parse_transcripts_with_gemini, convert_actions_to_feature_arrays, solve_irl

data = load_json('data/transcripts.json')
cleaned = [normalize_speakers(conv['conversation']) for conv in data]
trajectories = []
for conv in cleaned:
		actions = parse_transcripts_with_gemini(conv, gemini_client, prompt_template, action_list)
		traj = convert_actions_to_feature_arrays(actions, ACTION_FEATURE_MAP)
		trajectories.append(traj)

theta_hat, diagnostics = solve_irl(trajectories, lambda_reg=0.1)
print('learned weights:', theta_hat)
print('diagnostics:', diagnostics)
```

Example expected output (interpretation):

```
learned weights: [ 1.2, -0.4, 0.8, 0.6 ]

# Interpretation:
# - Positive weight on Empathy_Apology => agents prefer showing empathy.
# - Negative on Explain_Policy_Rigid => agents avoid rigid policy explanations.
```
--

## Configuration, hyperparameters and tuning

- `lambda_reg` (regularization): prevents large weights; try 0.01–10 range.
- `maxiter`: optimizer iterations; default 200–1000 depending on data size.
- `init_w`: initial weights; zero vector is OK but if you have prior beliefs use them.
- `optimizer`: BFGS or L-BFGS-B; choose L-BFGS-B if you need box constraints.

Diagnostics to inspect after training:
- $\Phi_{expert}$ vs $\Phi_{model}(\theta)$ — these should be close.
- final loss value and convergence message from `scipy.optimize`.

--

# Phase 0 Findings: ReProver Architecture Investigation

**Date:** 2026-02-18
**Source:** ReProver repository (https://github.com/lean-dojo/ReProver), commit at HEAD

## 1. Model Architecture

- **Base model:** T5ForConditionalGeneration (encoder-decoder)
- **Tokenizer:** ByT5Tokenizer (byte-level)
- **Max input sequence length:** 2048 bytes
- **Max output sequence length:** 512 bytes
- **Beam search default:** 64 beams (`num_sampled_tactics=64` in `evaluate.py:111`)
- **Length penalty:** 0.0

## 2. Encoder Input Format (THE CRITICAL FINDING)

ReProver has two operational modes:

### Mode 1: Without Retrieval (`HuggingFaceGenerator`)

The encoder receives **only the current proof state string**:

```
[proof state, e.g., "x y : ℕ\n⊢ x + y = y + x"]
```

Source: `tactic_generator.py:196-210`
```python
async def generate(self, state: str, ...):
    state = self.template % state  # template defaults to "%s"
    tokenized_state = self.tokenizer(state, max_length=self.max_inp_seq_len, ...)
```

No tactic history, no file path, no theorem name enters the encoder.

### Mode 2: With Retrieval (`RetrievalAugmentedGenerator`)

The encoder receives **retrieved premises + current proof state**:

```
[serialized premise 1 code]\n\n[serialized premise 2 code]\n\n...\n\n[proof state]
```

Source: `tactic_generator.py:278-298` and `common.py:357-378`
```python
async def generate(self, state, file_path, theorem_full_name, theorem_pos, num_samples):
    retrieved_premises, _ = self.retriever.retrieve(
        state, file_path, theorem_full_name, theorem_pos, max_num_retrieved
    )
    aug_state = format_augmented_state(state, retrieved_premises, self.max_inp_seq_len)
    return await self.hf_gen.generate(aug_state, ...)
```

The retrieval query is `(state, file_path, theorem_full_name, theorem_pos)` — all of which are properties of the CURRENT proof step, not the tactic history.

## 3. What DOES NOT Enter the Encoder

At no point in the code does the following information enter the model:
- **Previous tactics** (τ_{1}, ..., τ_{i-1})
- **Previous proof states** (s_{1}, ..., s_{i-1})
- **Step index** (which step we're on)
- **Any explicit history representation**

The proof search (`proof_search.py:186-190`) extracts the current tactic state from the search node:
```python
if isinstance(search_node.state, TacticState):
    ts = search_node.state.pp  # Pretty-printed current tactic state
else:
    ts = search_node.state.unsolved_tactic_state
suggestions = await self._generate_tactics(ts)
```

## 4. Training Data Format

During training (`generation/datamodule.py:44-61`), each training example is:
```python
{
    "state": tac["state_before"],   # Current proof state
    "tactic": tactic,                # The tactic to predict (output)
}
```

If retrieval predictions are available, the state is augmented with retrieved premises (`datamodule.py:69-77`). But the training target is always a single (state → tactic) pair with no history.

## 5. Conclusion: CASE A — ReProver is State-Markov by Architecture

**ReProver's output distribution at proof step i is a deterministic function of:**
- The current proof state string s_i (always)
- Retrieved premises (in retrieval mode), which are themselves a deterministic function of s_i + theorem metadata (file_path, theorem_name, theorem_pos)

**Tactic history does not enter the model.** The model is state-Markov by construction, not by approximation. The effective context order is trivially k=0 (with respect to tactic history).

## 6. Implications for the Experiment

Per the methodology (Section 3.1, Case A):
- The Markov-order-of-tactic-history question is trivially answered: k=0.
- The experiment reframes to goal-state diversity and the diagnostic ablation (state-only vs state+premises).
- Per the data sparsity fallback: if goal-state collisions are rare (likely), report a goal-state diversity census.
- The paper conclusion should be: "ReProver is state-Markov by architecture; the relevant complexity parameter for state preparation is the number of distinct goal states at each depth, not the tactic-history Markov order."

## 7. For the Paper: State-Only vs. Retrieval-Augmented Comparison

The remaining interesting question is the **diagnostic ablation** (Section 7 of methodology):
- How much do the retrieved premises change the tactic distribution?
- This measures whether state-preparation needs to also encode retrieval, or whether the goal state alone suffices.

This requires running the model in both modes (with/without retrieval) on the same proof states.

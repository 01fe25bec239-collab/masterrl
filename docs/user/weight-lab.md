# Weight Lab

Open **Weight Lab** in your project and choose a ready model version. You can see what
changed during training, combine two versions or try a range of settings. Each change
creates an experimental version. Your original stays unchanged.

## See what changed

In **Inspector**, choose **Inspect weights**. MasterRL reads the safetensors files once and
saves the results for that version. Open a tensor to see how its values are distributed.

If the version has a matching base, the heatmap shows which layers changed most. A large
change alone doesn't tell you whether the model gives better answers. For large tensors,
MasterRL labels estimates based on a sample. Parameter counts are always exact.

## Try a change

In **Controls**, choose a method and adjust the slider.

| Goal | What to choose |
| --- | --- |
| Turn a LoRA adapter up or down | **Adapter strength**. Start at 1×. At 0× you get the base model. |
| Combine two models | **Linear merge**. Start at 50% for equal shares. **SLERP** uses a curved path between the weights. |
| Combine two fine-tunes of the same base | **TIES** resolves conflicting changes. **DARE** drops some changes and scales up the rest. |
| Change only certain layers | **Blend selected layers**. Enter layer numbers separated by commas. |
| Return to the recorded base | **Un-merge to base**. |

Merges need unquantized weights with matching architectures and tokenizers. TIES and DARE
also need the same recorded base. If an adapter includes replacement weights, choose
one saved without `modules_to_save`. Those weights cannot be scaled like LoRA updates.

Choose **Create experimental version**. When it's ready, choose a machine and engine under
**Playground preview**. Select **Start preview** and compare both versions on five prompts.

## Find a setting with the Experimenter

1. Enter your goal and the metric you want to improve. Add guard metrics for scores that
   must hold steady or improve. Choose an evaluation suite before starting the session.
2. Choose a provider, a range of settings and a machine. Set limits for runs, GPU hours,
   elapsed time and provider spending. Count each evaluation as a run.
3. Choose **Start session**, then **Try next setting**. The provider receives your goal,
   metrics, ranges and recent suggestions. You can follow each step in the journal.
4. Evaluate the original first, then each candidate on the same suite. Choose **Compare
   results** to see the changes and their 95% confidence intervals.

For training in Advanced mode, short trials use one tenth of the planned steps, with a
minimum of one. **Run best trial at full size** picks the trial with the lowest final
training loss. Use the evaluation results to decide whether to keep it.

## Choose when to approve

**Auto-review** checks each action against your plan. **Ask every time** waits for approval
before using compute. **Full permission** skips plan review for this session. Check the
**Approval inbox** for requests or choose **Stop session** to end the experiment.

Hard limits apply in every mode. To raise them, start a new session. **Apply recommendation**
requests human review. The project's promotion rules still apply.

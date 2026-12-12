# Diagnostics — the graphics card and the log

<!-- quick card | system -->
**Check the graphics card**

> See whether this computer can train on its graphics card, which is many times faster than its processor.

1. Open **Diagnostics**, the last section of Step 2.
2. Under **System**, a green line names the graphics card: training can use it.
3. An amber line saying no GPU is available: rounds run on the processor, far more slowly.
4. An amber line saying torch is not installed: the environment is incomplete. Install it again.
5. Pick **GPU** or **CPU** under **Device**, in **Training setup**.

Tip: A card named here can still run out of memory on a big round. Lower **Batch size** then.

Related: [System](#system) · [Training setup](step2_training_setup.md#epochs-batch-size-device)
<!-- /quick -->

<!-- quick card | log-output -->
**Find a message in the log**

> **Log output** lists what Step 2 did in this session: rounds, saves, warnings and errors.

1. Open **Diagnostics** and scroll **Log output**. The newest line is at the bottom.
2. Each line starts with a tag in brackets: TRAIN for training, CURATION for the model, SEGMENT for Segment.
3. A failed round has a TRAIN FAILED line naming the view and the error.
4. A pair left out of a round is named there too.

Tip: The log starts empty in each session. It is not saved with the project.

Related: [Log output](#log-output) · [When a round fails](step2_round_run.md#messages)
<!-- /quick -->

<!-- quick card | the-session-file -->
**Copy the log to ask for help**

> Send the log with your question, so the cause can be found.

1. Click in **Log output**, press Ctrl+A to select it all, then Ctrl+C.
2. Paste it into your message. Say what you pressed and what you expected.
3. After a crash, also send the newest session file from the crash logs folder of .epicycle, in your home folder.
4. That file names your folders, so your user name is in it. Read it before posting it publicly.

Tip: The folder keeps the last ten session files. A session file survives a crash; the panel's log does not.

Related: [The session file](#the-session-file) · [Log output](#log-output)
<!-- /quick -->

Diagnostics is the last section of Step 2. It changes nothing: it says what this computer can train on, and what Step 2 has done in this session.

## How Diagnostics works

Two blocks: the graphics card, and the log.

**System** is checked once, when Step 2 starts: it asks PyTorch for a graphics card. **Log output** collects Step 2's own lines as they happen: rounds, saves, model switches, warnings and errors. Neither block changes anything.

## System

Whether training can use a graphics card.

The line under the title reads "What this computer can train on." Under it one line starts with GPU.

| Line | What it means |
|---|---|
| GPU followed by a name, in green | PyTorch found that graphics card; rounds and Segment can use it. |
| GPU not available (CPU only), in amber | No usable graphics card. Rounds run on the processor, many times slower. |
| GPU torch not installed, in amber | PyTorch is missing from the environment; install EpiCycle's environment again. |
| GPU unknown | The check failed; the line says nothing either way. |

Training on a graphics card is many times faster than on the processor. **Device**, in **Training setup**, picks which one a round uses; with no card found, pick **CPU**.

## Log output

A running record of this session.

The line under the title reads "Training events, checkpoint saves and pipeline messages." A checkpoint is a saved copy of the model. Look here when something did not behave as expected:

- each round's start, its progress and end, with the loss;
- a line when a model is saved, and when Segment switches to it;
- warnings and errors, with a TRAIN FAILED line naming the view that failed;
- a finalized slice left out of a round, because its image or mask was missing or held too few objects.

Each line starts with a tag in brackets that says which part wrote it. TRAIN, CURATION, SEGMENT and HISTORY are the usual ones. The newest line is at the bottom.

The log starts empty in each session, and it is not saved with the project. Copy it before you close napari if you need it.

## The session file

A copy of the console that survives a crash.

EpiCycle also writes each session's console output to a file, one per session. They are in your home folder, under `.epicycle/crash_logs/`; the last ten are kept. After a crash the file ends with the error, which is often the only trace left.

Warning: The session file lists the folders and files you opened, and their paths include your user name. Read it before you post it publicly.

To copy the panel's log: click in **Log output**, press **Ctrl+A**, then **Ctrl+C**. Paste it into your message with what you pressed and what you expected.

## Problems

What to do when this section points at a problem.

### No GPU on a computer that has one

The graphics card's driver, or PyTorch's CUDA build, does not match. Install EpiCycle's environment again, following the install steps in EpiCycle's README, then restart napari.

### A round failed

Find its TRAIN FAILED line in **Log output**. Out of memory: lower **Batch size** in **Training setup**. See [Train a round](step2_round_run.md#problems).

## Related

The guides this section supports.

- [Train a round](step2_round_run.md): the rounds the log reports on.
- [Training setup](step2_training_setup.md): **Device** and **Batch size**.

# Running Training Sessions

This guide explains how to clone the repository, set up the environment, configure experiments, and run training sessions.

---

# 1. Clone the Repository

Clone the repository into your working directory:

```bash
git clone https://github.com/deepPNClab/emg-crossformer.git
cd emg-crossformer
```
---

# 2. Set Up the Environment

Create a new Conda environment (Python 3.11 is recommended):

```bash
conda create -n emgcrossformer python=3.11
```

Activate the environment:

```bash
conda activate emgcrossformer
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

# 3. Training Sessions

This section explains how to configure and run a training session.

## 3.1 Configure a Training Session

All experiment settings are defined through **YAML configuration files** located in the `config/` folder.

### `run.yaml`

This file contains the **main session configuration**.

Key parameters:

* **mode** — evaluation protocol
  Allowed values:

  * `intra-subject`
  * `inter-subject-loso`
  * `inter-subject-nlnso`

* **database** — dataset used during evaluation

* **model** — model architecture to train

* **device** — computation device (e.g. `cpu`, `cuda`).
  Distributed Data Parallel (DDP) is currently **not supported**.

* **yaml** — paths to the other configuration files used in the session.

---

### `paths.yaml`

Defines filesystem paths used during training:

* path to the **Ninapro dataset**
* directories used to save:

  * trained model weights
  * performance dictionaries
  * TensorBoard logs

---

### `model.yaml`

Defines model initialization parameters.

Each model is specified using:

* a **key corresponding to the model class name**
* a set of **parameters passed to the constructor**

Example structure:

```yaml
EMGCrossFormer:
  embedding_size: 128
  nqueries: 41
  ...
```

---

### `augmentation.yaml`

Defines the **data augmentation pipeline** used during training.

Key components:

* **parameters** — arguments randomly sampled during augmentation
* **augmenter** — augmentation strategy

Each `augX` entry specifies a sequence of augmentations applied **in order**.

The `p` list defines the **probability of selecting each augmentation sequence**.

Example:

```yaml
augmenter:
  aug1:
    - add_noise_SNR
    - warp_signal
  aug2:
    - identity
  p:
    - 0.7
    - 0.3
```

In this example:

* Each mini-batch has:

  * **70% probability** of applying `aug1`
  * **30% probability** of applying `aug2`
* If `aug1` is selected:

  * `add_noise_SNR` is applied
  * then `warp_signal`
* Parameters are randomly sampled from the `parameters` section.

---

### `dataloading.yaml`

Defines which data is **preloaded and preprocessed**.

#### `preloading`

Specifies:

* **subjects**
* **repetitions**
* **classes**

Rules:

* Use `"all"` to load everything
* Otherwise provide a **list of IDs**

Examples:

```yaml
subjects: "all"
repetitions: [1,2,3]
classes: 41
```

Class handling notes:

* Only **Ninapro exercises B and C** are used for supervised training.
* They are **renumbered from 1 to 40**
* **0 represents the rest class**

#### `preprocessing`

Defines preprocessing steps applied **before sample extraction**.

---

### `train.yaml`

Defines **training hyperparameters**, including:

* maximum number of epochs
* batch size
* optimizer
* learning rate
* loss function
* mixed precision training
* gradient clipping

It also allows specifying subsets of:

* subjects
* repetitions
* classes

A separate set of parameters is defined for each **evaluation protocol**, according to the `mode` specified in `run.yaml`.

---

# 4. Run a Training Session

Once the configuration is ready, start training from the project root:

```bash
python3 main.py
```

To run training with a **custom configuration file**:

```bash
python3 main.py -c /path/to/custom/run.yaml
```

---

# 5. Inspect Training Results

After training completes, results are stored in two directories.

## `logs/`

Contains **TensorBoard event files** used to inspect training dynamics.

Launch TensorBoard with:

```bash
tensorboard --logdir logs
```

---

## `results/`

Contains:

* the **best model weights**
* a **performance dictionary** computed on the test set

The performance dictionary includes:

* logits
* ground-truth labels
* multi-class evaluation metrics

---

# 6. Aggregate Results

To summarize the results of a specific model and evaluation protocol:

```bash
python3 gather_results.py --path results --mode modality --model EMGCrossFormer
```
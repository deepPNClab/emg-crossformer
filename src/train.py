# code taken, simplified and improved from selfEEG
# see https://github.com/MedMaxLab/selfEEG/blob/main/selfeeg/ssl/base.py

from collections import OrderedDict
from collections.abc import Iterable, Callable
import os
import sys
import torch
import tqdm
from torch.utils.tensorboard import SummaryWriter
from typing import Optional, Union
from .loss import DynamicConfusionCrossEntropy

__all__ = [
    "EarlyStopping",
    "evaluate_loss",
    "train",
]


def evaluate_loss(
    loss_fun: Callable,
    arguments: torch.Tensor or list[torch.Tensor],
    loss_arg: Union[list, dict] = None,
):
    # multiple if else to assess which syntax use for loss function call
    if isinstance(arguments, list):
        if loss_arg == None or loss_arg == []:
            loss = loss_fun(*arguments)
        elif isinstance(loss_arg, dict):
            loss = loss_fun(*arguments, **loss_arg)
        else:
            loss = loss_fun(*arguments, *loss_arg)
    else:
        if loss_arg == None or loss_arg == []:
            loss = loss_fun(arguments)
        elif isinstance(loss_arg, dict):
            loss = loss_fun(arguments, **loss_arg)
        else:
            loss = loss_fun(arguments, *loss_arg)
    return loss


class EarlyStopping:
    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 1e-9,
        improvement: str = "decrease",
        monitored: str = "validation",
        record_best_weights: bool = True,
        device: str or torch.device = None,
    ):
        if device is None:
            self.device = torch.device("cpu")
        else:
            if isinstance(device, str):
                self.device = torch.device(device.lower())
            elif isinstance(device, torch.device):
                self.device = device
            else:
                raise ValueError("device must be a string or a torch.device instance")

        self.patience = int(max(0,patience))

        if isinstance(monitored, str) and (monitored.lower() in ["validation", "train"]):
            self.monitored = monitored.lower()
        else:
            raise ValueError("supported monitoring modes are train or validation")

        if min_delta < 0:
            raise ValueError("min_delta must be >= 0. ")
        else:
            self.min_delta = min_delta

        if improvement.lower() not in ["decrease", "increase"]:
            raise ValueError("improvement must be decrease or increase")
        else:
            self.improvement = improvement.lower()

        self.record_best_weights = record_best_weights
        self.best_loss = 1e12 if improvement.lower() == "decrease" else -1 * 1e12

        self.best_model = None
        self.counter = 0
        self.earlystop = False

    def __call__(self):
        return self.earlystop

    def early_stop(self, loss, count_add=1):
        if self.improvement == "decrease":
            # Check if current loss is better than recorded best loss
            if loss < (self.best_loss - self.min_delta):
                self.best_loss = loss
                self.counter = 0
            else:
                self.counter += count_add
                if self.counter >= self.patience:
                    self.earlystop = True

        elif self.improvement == "increase":  # mirror with increase option
            if loss > (self.best_loss + self.min_delta):
                self.best_loss = loss
                self.counter = 0
            else:
                self.counter += count_add
                if self.counter >= self.patience:
                    self.earlystop = True

    def rec_best_weights(self, model):
        self.best_model = OrderedDict(
            [(k, v.to(device=self.device, copy=True)) for k, v in model.state_dict().items()]
        )

    def restore_best_weights(self, model):
        model.to(device=self.device)
        model.load_state_dict(self.best_model)

    def reset_counter(self):
        self.counter = 0
        self.earlystop = False


def train(
    model:                 torch.nn.Module,
    train_dataloader:      torch.utils.data.DataLoader,
    epochs                 = 100,
    optimizer              = None,
    augmenter              = None,
    loss_func              = None,
    loss_args              = [],
    validation_loss_func   = None,
    validation_loss_args   = [],
    lr_scheduler           = None,
    EarlyStopper           = None,
    validation_dataloader  = None,
    amp                    = False,
    max_norm               = None,
    verbose                = True,
    device                 = None,
    return_loss_info       = False,
    log_to_tensorboard     = False,
    log_dir                = "logs",
    run_name               = None,
):
    """
    Train a PyTorch model with optional validation, AMP, gradient clipping,
    early stopping, learning rate scheduling, data augmentation, and
    TensorBoard logging.

    Parameters
    ----------
    model : torch.nn.Module
        The neural network model to train.

    train_dataloader : torch.utils.data.DataLoader
        DataLoader providing the training data.

    epochs : int, default=100
        Number of training epochs.

    optimizer : torch.optim.Optimizer, optional
        Optimizer used to update model parameters.

    augmenter : callable or iterable, optional
        Data augmentation function(s) applied to input batches before
        forwarding through the model.

    loss_func : callable, optional
        Training loss function.

    loss_args : list, default=[]
        Additional arguments passed to the training loss function.

    validation_loss_func : callable, optional
        Loss function used during validation. If None and validation is
        enabled, `loss_func` is used.

    validation_loss_args : list, default=[]
        Additional arguments passed to the validation loss function.

    lr_scheduler : torch.optim.lr_scheduler._LRScheduler, optional
        Learning rate scheduler updated after each epoch.

    EarlyStopper : object, optional
        Early stopping handler. Must implement:
            - early_stop(metric)
            - __call__()
            - optional weight recording/restoring methods

    validation_dataloader : torch.utils.data.DataLoader, optional
        If provided, validation is performed after each epoch.

    amp : bool, default=False
        If True, enables Automatic Mixed Precision (AMP) training.

    max_norm : float, optional
        If provided, gradient clipping is applied using
        torch.nn.utils.clip_grad_norm_ with this maximum norm.

    verbose : bool, default=True
        If True, prints training progress using tqdm.

    device : str or torch.device, optional
        Device on which to train ('cpu', 'cuda', etc.).
        Defaults to 'cpu' if None.

    return_loss_info : bool, default=False
        If True, returns a dictionary containing per-epoch
        training and validation losses.

    log_to_tensorboard : bool, default=False
        If True, logs training/validation loss and learning rate
        to TensorBoard.

    log_dir : str, default="runs"
        Root directory for TensorBoard logs.

    run_name : str, optional
        Subdirectory name inside `log_dir`. Useful for cross-validation
        (e.g., "fold_0", "fold_1", etc.).

    Returns
    -------
    dict or None
        If `return_loss_info=True`, returns:
            {epoch_index: [train_loss, val_loss]}
        Otherwise, returns None.

    Notes
    -----
    - If `validation_dataloader` is provided but
      `validation_loss_func` is None, the training loss function
      is used for validation.
    - If AMP is enabled, gradient scaling is handled via
      torch.amp.GradScaler.
    - TensorBoard logging (if enabled) writes:
        * Loss/train
        * Loss/val
        * LearningRate
    - Early stopping (if provided) can interrupt training early
      and optionally restore best model weights.
    """

    if device is None:
        device = 'cpu'
    if amp:
        scaler = torch.amp.GradScaler()

    perform_validation = False
    if validation_dataloader is not None:
        perform_validation = True
        if validation_loss_func is None:
            validation_loss_func = loss_func
        if validation_loss_args is None:
            validation_loss_args = loss_args
    
    loss_info = {i: [None, None] for i in range(epochs)}
    N_train = len(train_dataloader)
    N_val = 0 if validation_dataloader is None else len(validation_dataloader)
    model.to(device=device)

    # add summary writer for tensorboard if set to True
    writer = None
    if log_to_tensorboard:
        if run_name is not None:
            full_log_dir = os.path.join(log_dir, run_name)
        else:
            full_log_dir = log_dir
        writer = SummaryWriter(log_dir=full_log_dir)

    # if a custom loss from src is applied, move it to the device
    if isinstance(loss_func, DynamicConfusionCrossEntropy):
        loss_func.to(device=device)
    
    for epoch in range(epochs):
        print(f"epoch [{epoch+1:6>}/{epochs:6>}]") if verbose else None

        # see loss file
        if isinstance(loss_func, DynamicConfusionCrossEntropy):
            loss_func.set_epoch(epoch)
            if loss_func.current_epoch >= loss_func.warmup_epochs:
                cm = loss_func.compute_confusion_matrix(
                    model, validation_dataloader, device
                )
                loss_func.update_weights_from_confusion(cm)
            
        train_loss = 0
        val_loss = 0
        train_loss_tot = 0
        val_loss_tot = 0

        if not (model.training):
            model.train()
            
        with tqdm.tqdm(
            total=N_train + N_val,
            ncols=100,
            bar_format="{desc}{percentage:3.0f}%|{bar:15}| {n_fmt}/{total_fmt}"
            " [{rate_fmt}{postfix}]",
            disable=not(verbose),
            unit=" Batch",
            file=sys.stdout,
        ) as pbar:
            pbar.set_description(f" train")
            for batch_idx, (X, Ytrue) in enumerate(train_dataloader):

                optimizer.zero_grad()

                # possible cases: X is tensor or not, Augmenter is iterable or not
                if isinstance(X, torch.Tensor):
                    X = X.to(device=device)
                    if augmenter is not None:
                        X = augmenter(X)
                else:
                    if augmenter is not None:
                        if isinstance(augmenter, Iterable):
                            Nmin = min(len(augmenter), len(X))
                            for i in range(Nmin):
                                X[i] = X[i].to(device=device)
                                X[i] = augmenter[i](X[i])
                            for i in range(Nmin, len(X)):
                                X[i] = X[i].to(device=device)
                        else:
                            for i in range(len(X)):
                                X[i] = X[i].to(device=device)

                            # NOTE: This part covers the cases investigated in the study
                            #       not all possible combinations of input modalities
                            X2 = torch.cat(X, dim=1)
                            X2 = augmenter(X2)
                            if len(X)>2:
                                X[0] = X2[:,:12]
                                X[1] = X2[:,12:12+36]
                                X[2] = X2[:,12+36:]
                            elif len(X)==2:
                                if train_dataloader.dataset.split_upperarm_channels:
                                    X[0] = X2[:,:8]
                                    X[1] = X2[:,8:12]
                                else:
                                    X[0] = X2[:,:12]
                                    X[1] = X2[:,12:]
                    else:
                        for i in range(len(X)):
                            X[i] = X[i].to(device=device)

                if isinstance(Ytrue, torch.Tensor):
                    Ytrue = Ytrue.to(device=device)
                    if Ytrue.dtype == torch.int32:
                        Ytrue = Ytrue.to(dtype=torch.int64)
                else:
                    for i in range(len(Ytrue)):
                        Ytrue[i] = Ytrue[i].to(device=device)
                        if Ytrue[i].dtype == torch.int32:
                            Ytrue[i] = Ytrue[i].to(dtype=torch.int64)

                if amp:
                    with torch.amp.autocast(device_type=device, dtype=torch.float16):
                        if isinstance(X, torch.Tensor):
                            Yhat = model(X)
                        else:
                            Yhat = model(*X)
                        train_loss = evaluate_loss(loss_func, [Yhat, Ytrue], loss_args)
                        scaler.scale(train_loss).backward()
                        if max_norm is not None:
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
                        scaler.step(optimizer)
                        scaler.update()
                else: 
                    if isinstance(X, torch.Tensor):
                        Yhat = model(X)
                    else:
                        Yhat = model(*X)
                    train_loss = evaluate_loss(loss_func, [Yhat, Ytrue], loss_args)
                    train_loss.backward()
                    if max_norm is not None:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
                    optimizer.step()
                train_loss_tot += train_loss.item()
                
                # verbose print
                if verbose:
                    pbar.set_postfix_str(
                        f"tr_loss={train_loss_tot/(batch_idx+1):.3f}, "
                        f"vl_loss={val_loss_tot:.3f}"
                    )
                    pbar.update()
            train_loss_tot /= batch_idx + 1

            if lr_scheduler != None:
                lr_scheduler.step()

            # Perform validation if validation dataloader were given
            if perform_validation:
                model.eval()
                pbar.set_description(f"  val")
                with torch.no_grad():
                    val_loss = 0
                    for batch_idx, (X, Ytrue) in enumerate(validation_dataloader):

                        if isinstance(X, torch.Tensor):
                            X = X.to(device=device)
                        else:
                            for i in range(len(X)):
                                X[i] = X[i].to(device=device)

                        if isinstance(Ytrue, torch.Tensor):
                            Ytrue = Ytrue.to(device=device)
                            if Ytrue.dtype == torch.int32:
                                Ytrue = Ytrue.to(dtype=torch.int64)
                        else:
                            for i in range(len(Ytrue)):
                                Ytrue[i] = Ytrue[i].to(device=device)
                                if Ytrue[i].dtype == torch.int32:
                                    Ytrue[i] = Ytrue[i].to(dtype=torch.int64)

                        if isinstance(X, torch.Tensor):
                            Yhat = model(X)
                        else:
                            Yhat = model(*X)
                        val_loss = evaluate_loss(
                            validation_loss_func,
                            [Yhat, Ytrue],
                            validation_loss_args,
                        )
                        val_loss_tot += val_loss.item()
                        if verbose:
                            pbar.set_postfix_str(
                                f"tr_loss={train_loss_tot:.3f}, "
                                f"vl_loss={val_loss_tot/(batch_idx+1):.3f}"
                            )
                            pbar.update()

                    val_loss_tot /= batch_idx + 1

        # update writer after each epoch
        if writer is not None:
            writer.add_scalar("Loss/train", train_loss_tot, epoch)
            if perform_validation:
                writer.add_scalar("Loss/val", val_loss_tot, epoch)
            if optimizer is not None:
                current_lr = optimizer.param_groups[0]["lr"]
                writer.add_scalar("LearningRate", current_lr, epoch)

        # Deal with earlystopper if given
        if EarlyStopper != None:
            updated_mdl = False
            if EarlyStopper.monitored == "validation":
                curr_monitored = val_loss_tot
            else:
                curr_monitored = train_loss_tot
            EarlyStopper.early_stop(curr_monitored)
            if EarlyStopper.record_best_weights:
                if EarlyStopper.best_loss == curr_monitored:
                    EarlyStopper.rec_best_weights(model)
                    updated_mdl = True
            if EarlyStopper():
                if verbose:
                    print(f"no improvement after {EarlyStopper.patience} epochs.")
                    print(f"Training stopped at epoch {epoch}")
                if EarlyStopper.record_best_weights and not (updated_mdl):
                    EarlyStopper.restore_best_weights(model)
                if writer is not None:
                    writer.close()
                if return_loss_info:
                    return loss_info
                else:
                    return

        if return_loss_info:
            loss_info[epoch] = [train_loss_tot, val_loss_tot]

    if writer is not None:
        writer.close()
    if return_loss_info:
        return loss_info
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["DynamicConfusionCrossEntropy"]


class DynamicConfusionCrossEntropy(nn.Module):
    """
    Cross-entropy loss with dynamic misclassification weighting.

    The loss increases the penalty for mistakes that the model makes
    frequently. This is achieved by computing a confusion matrix on a
    validation set and converting it into a weight matrix.

    Idea
    ----
    If the model often confuses class A with class B, the loss will
    increase the penalty for predicting B when the true label is A.

    Weight definition
    -----------------
    The weight matrix W has shape [C, C]:

        W[predicted_class, true_class]

    - Correct predictions → weight = 1
    - Frequent confusions → weight > 1

    The final loss becomes:

        loss = W[pred, target] * CrossEntropy(logits, target)

    Warmup
    ------
    For the first `warmup_epochs`, the loss behaves as standard
    cross entropy to allow the model to learn stable representations
    before dynamic weighting begins.
    """

    def __init__(self, num_classes=41, warmup_epochs=10):
        super().__init__()
        self.num_classes = num_classes
        self.warmup_epochs = warmup_epochs
        self.current_epoch = 0
        self.default_ce = torch.nn.CrossEntropyLoss()

        # initialize weight matrix as identity (unit weight)
        self.register_buffer(
            "weight_matrix",
            torch.ones(num_classes, num_classes)
        )

    def update_weights_from_confusion(self, confusion_matrix):
        """
        Update the weighting matrix from a confusion matrix.

        Parameters
        ----------
        confusion_matrix : Tensor [C, C]
            rows = ground-truth classes
            cols = predicted classes

        Processing
        ----------
        1. Normalize each row (per true class).
        2. Convert misclassification frequencies into weights.
        3. Transpose to obtain W[pred, target].
        4. Set diagonal to 0 (no penalty for correct predictions).
        5. Add baseline 1 so correct predictions keep weight = 1.
        """

        # Normalize row-wise (per ground-truth class)
        cm = confusion_matrix.float()
        row_sums = cm.sum(dim=1, keepdim=True) + 1e-8
        normalized = cm / row_sums

        # We want weights based on misclassification frequency
        # transpose to get W[pred, gt]
        weights = normalized.t()

        # zero diagonal (correct predictions)
        weights.fill_diagonal_(0.0)

        # add baseline 1 so correct predictions remain 1
        weights = 1.0 + weights

        self.weight_matrix = weights

    def set_epoch(self, epoch):
        self.current_epoch = epoch

    @torch.no_grad()
    def compute_confusion_matrix(self, model, valloader, device):
        """
        Compute a confusion matrix on a validation dataset.

        This matrix is later used to update the loss weights.

        Parameters
        ----------
        model : torch.nn.Module
            Model used for predictions.

        valloader : DataLoader
            Validation dataloader.

        device : torch.device
            Device used for evaluation.

        Returns
        -------
        Tensor [C, C]
            Confusion matrix:
                rows = ground truth
                cols = predicted class
        """

        cm = None
    
        model.to(device=device)
        model.eval()
        with torch.no_grad():
            for (X1, X2), Y in valloader:
                X1 = X1.to(device)
                if X2 is not None:
                    X2 = X2.to(device)
                Y = Y.to(device=device, dtype=torch.int64)
                logits = model(X1, X2)
                
                # initialize matrix according to number of classes
                if cm is None:
                    cm = torch.zeros(logits.shape[-1], logits.shape[-1], device=device)
                preds = torch.argmax(logits, dim=1)
    
                for t, p in zip(Y.view(-1), preds.view(-1)):
                    cm[t.long(), p.long()] += 1

        return cm

    def forward(self, logits, targets):
        """
        Compute the weighted cross-entropy loss.

        During warmup:
            Standard cross entropy.

        After warmup:
            CE is multiplied by a weight depending on the
            (predicted class, target class) pair.
        """
        
        if self.current_epoch < self.warmup_epochs:
            return self.default_ce(logits, targets)

        log_probs = F.log_softmax(logits, dim=1)
        batch_size = logits.size(0)

        # predicted class indices
        preds = torch.argmax(logits, dim=1)

        # base CE loss per sample
        ce_loss = F.nll_loss(log_probs, targets, reduction='none')

        # gather pairwise weights W[pred, target]
        weights = self.weight_matrix[preds, targets]

        weighted_loss = weights * ce_loss
        return weighted_loss.mean()
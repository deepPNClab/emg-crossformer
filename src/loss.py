import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "DynamicConfusionCrossEntropy",
    "LossCombined",
    "SupConLoss"
]

class SupConLoss(nn.Module):
    """
    Supervised Contrastive Learning Loss.
    Adapted from Khosla et al. (2020): https://arxiv.org/abs/2004.11362
    """
    def __init__(self, temperature=0.07, base_temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature

    def forward(self, features, labels):
        """
        Args:
            features: hidden vector of shape [B, D]. Must be L2-normalized
            labels: ground truth of shape [B].
        Returns:
            A scalar loss value.
        """
        device = features.device
        batch_size = features.shape[0]

        # Create a mask that identifies which samples belong to the same class
        labels = labels.contiguous().view(-1, 1)
        if labels.shape[0] != batch_size:
            raise ValueError('Num of labels does not match num of features')
        
        # mask[i, j] = 1 if sample i and j have the same label, 0 otherwise
        mask = torch.eq(labels, labels.T).float().to(device)

        # Compute dot product (cosine similarity since features are L2 normalized)
        # Shape: [B, B]
        anchor_dot_contrast = torch.div(
            torch.matmul(features, features.T),
            self.temperature
        )

        # For numerical stability, subtract the maximum value in each row
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # Mask out self-contrast
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        # Compute log probabilities
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-9)

        # Compute the mean of log-likelihood over positive samples
        # Mask out the negatives
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-9)

        # Apply temperature scaling and flip the sign for gradient descent
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos

        return loss.mean()


class LossCombined(nn.Module):
    def __init__(
        self,
        label_smoothing=0.01, 
        temperature=0.07,
        base_temperature=0.07,
        lambda_supcon=1.5,
        lambda_aux=1.0,
        lambda_handcraft=2.0 ,
        lambda_ce = 3.0
    ):
        super(LossCombined, self).__init__()
        self.ce_loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.sc_loss = SupConLoss(temperature, base_temperature)
        self.hc_loss = nn.L1Loss()
        
        self.lambda_supcon = lambda_supcon
        self.lambda_aux = lambda_aux
        self.lambda_handcraft = lambda_handcraft
        self.lambda_ce = lambda_ce
    
    def forward(self, x, y):
        # 1. Main Classification Logits
        logit = x[0]
        
        # 2. Main Embeddings (L2 Normalization is REQUIRED here for SupCon)
        embeddings = F.normalize(x[1], p=2, dim=1)
        
        # 3. Auxiliary Logits
        logits_aux_enc = x[2]
        logits_aux_fuse = x[3]
        
        # 4. Handcrafted Features
        hand_crafted = x[4] 
        hand_pred = x[5]

        # 5. Auxiliary embeddings
        enc1_embedding = F.normalize(x[6], p=2, dim=1)
        enc2_embedding = F.normalize(x[7], p=2, dim=1)
        
        # 6. Combine Losses
        if len(x) < 9:
            loss_total = (
                self.lambda_ce * self.ce_loss(logit, y)  # Main classification
                + self.lambda_supcon * self.sc_loss(embeddings, y)  # Representation clustering
                + self.lambda_aux * self.ce_loss(logits_aux_enc, y)  # Encoder deep supervision
                + self.lambda_aux * self.ce_loss(logits_aux_fuse, y) # Fuser deep supervision
                + self.lambda_supcon*self.sc_loss(enc1_embedding, y) # Enc1 Embedding clustering
                + self.lambda_supcon*self.sc_loss(enc2_embedding, y) # Enc2 Embedding clustering
                + self.lambda_handcraft * self.hc_loss(hand_pred, hand_crafted) # Feature matching
            )
        else:
            enc3_embedding = F.normalize(x[8], p=2, dim=1)
            loss_total = (
                self.lambda_ce * self.ce_loss(logit, y)  # Main classification
                + self.lambda_supcon * self.sc_loss(embeddings, y)  # Representation clustering
                + self.lambda_aux * self.ce_loss(logits_aux_enc, y)  # Encoder deep supervision
                + self.lambda_aux * self.ce_loss(logits_aux_fuse, y) # Fuser deep supervision
                + self.lambda_supcon*self.sc_loss(enc1_embedding, y) # Enc1 Embedding clustering
                + self.lambda_supcon*self.sc_loss(enc2_embedding, y) # Enc2 Embedding clustering
                + self.lambda_supcon*self.sc_loss(enc3_embedding, y) # Enc3 Embedding clustering
                + self.lambda_handcraft * self.hc_loss(hand_pred, hand_crafted) # Feature matching
            )
        
        return loss_total


# NOTE: this was a failed experiment. I leave it here for transparency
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
    def compute_confusion_matrix(self, model, dataloader, device):
        """
        Compute a confusion matrix on a validation dataset.

        This matrix is later used to update the loss weights.

        Parameters
        ----------
        model : torch.nn.Module
            Model used for predictions.

        dataloader : DataLoader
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
            for X, Y in dataloader:

                if isinstance(X, torch.Tensor):
                    X = X.to(device)
                    logits = model(X)
                else:
                    X1 = X[0].to(device)
                    X2 = X[1].to(device)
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
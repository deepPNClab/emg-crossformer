# class training
import argparse
import copy
from pathlib import Path
import pickle
import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    cohen_kappa_score,
    matthews_corrcoef
)

from src.dataset import EMGDataset
from src.train import EarlyStopping, train
from src import augmentation as aug
from src import models
from src import utils
from src import loss


def load_session_params(filename):
    session_param = {}
    session_param['main'] = utils.load_yaml(filename)
    for key, yamlfile in session_param['main']['yaml'].items():
        session_param[key] = utils.load_yaml(yamlfile)
    return session_param


class SessionTrainer(object):
    def __init__(self, config):

        self.configs = config
        
        # unpack main configs
        self.mode =  config['main']['mode']
        self.model = config['main']['model']
        self.database = config['main']['database']
        self.device = config['main']['device']


    def run_session(self):

        root_save_path = os.path.join(self.configs['paths']['results'], self.mode)
        Path(os.path.join(root_save_path, self.model, 'model_weights')).mkdir(parents=True, exist_ok=True)
        Path(os.path.join(root_save_path, self.model, 'performance_dict')).mkdir(parents=True, exist_ok=True)
        fold_name = 'fold' if 'nlnso' in self.mode else 'subject'

        root_log_path = os.path.join(self.configs['paths']['logs'], self.mode, self.model)
        require_tensorboard_log = self.configs['train'][self.mode]['log_to_tensorboard']
        if require_tensorboard_log:
            Path(root_log_path).mkdir(parents=True, exist_ok=True)
        else:
            log_dir = "logs"

        dataset = self._create_dataset()
        augmenter = self._create_augmenter()
        cross_validation_iterator = self._create_cross_validation_iterator()
        
        # static elements for each training
        train_params_dict = self.configs['train'][self.mode]
        train_loss_func = self._get_loss('train')
        val_loss_func = self._get_loss('validation')
        
        for n, (train_subjects, val_subjects, test_subjects) in enumerate(cross_validation_iterator):

            # handle train path (/mode/model/subject)
            idx = n + 1 # starting from subject 1
            if 'nlnso' in self.mode:
                idx = str(n//4 + 1) + '_' + str(n%5 + 1) # from 1 to outer/inner folds
            model_save_path = os.path.join(
                root_save_path, self.model, "model_weights", f"{fold_name}_{idx}.pt")
            result_save_path = os.path.join(
                root_save_path, self.model, "performance_dict", f"{fold_name}_{idx}.pickle")
            if require_tensorboard_log:
                log_dir = os.path.join(root_log_path, f"{fold_name}_{idx}")
            
            train_dataloader = self._create_dataloader(dataset, train_subjects, split='train')
            val_dataloader = self._create_dataloader(dataset, val_subjects, split='validation')
            test_dataloader = self._create_dataloader(dataset, test_subjects, split='test')

            earlystopper = EarlyStopping(
                patience=train_params_dict['earlystopping']['patience']
            )

            model = self._initialize_model()
            optimizer = self._get_optimizer(model)

            if self.configs['main']['seed'] is not None:
                utils._reset_seed(self.configs['main']['seed'])
            
            start_training_time = time.time()
            loss_history = train(
                model                  = model,
                train_dataloader       = train_dataloader,
                epochs                 = train_params_dict['epochs'], # 100
                optimizer              = optimizer,
                augmenter              = augmenter, # None
                loss_func              = train_loss_func,
                validation_loss_func   = val_loss_func,
                lr_scheduler           = None,
                EarlyStopper           = earlystopper,
                validation_dataloader  = val_dataloader,
                amp                    = train_params_dict['amp'],
                max_norm               = train_params_dict['max_norm'],
                verbose                = train_params_dict['verbose'],
                device                 = self.device,
                log_to_tensorboard     = train_params_dict['log_to_tensorboard'],
                log_dir                = log_dir,
                return_loss_info       = True,
            )
            end_training_time = time.time()

            if train_params_dict['verbose']:
                print(f"training completed in {end_training_time - start_training_time:.2f} seconds")

            earlystopper.restore_best_weights(model)
            result_dict = self._evaluate_model(model, test_dataloader)
            result_dict['loss_history'] = loss_history

            if train_params_dict['verbose']:
                print(f"balance accuracy: {result_dict['accuracy_weighted']:.3f}")

            model.to(device='cpu')
            model = model.eval()

            self._save_model(model, model_save_path)
            self._save_results(result_dict, result_save_path)

        return None
    
    def _create_dataset(self):

        database = self.configs['main']['database']
        database_string = f"DB{database}"
        
        preloading_dict = self.configs['dataloading']['preloading'][database_string]
        if isinstance(preloading_dict['classes'], int):
            preloading_dict['classes'] = [i for i in range(preloading_dict['classes'])]
        
        preprocessing_dict = self.configs['dataloading']['preprocessing']

        dataset_params = {
            "dataroot": self.configs['paths']['data'],
            "databases": [database],
            **preloading_dict,
            **preprocessing_dict
        }
        dataset = EMGDataset(**dataset_params)
        return dataset
    
    def _create_augmenter(self):
        augmentation_spec = self.configs['augmentation']['augmenter']
        augmentation_params = self.configs['augmentation']['parameters']
        
        N = len(augmentation_spec) - 1
        final_aug_list = []

        # iterate over each aug_i, which is a
        # - a random augmentation
        # - a sequence of augmentations
        for i in range(1, N+1):
            key = f"aug{i}"

            # iterate over each element in aug_i
            single_aug_list = []
            for aug_name in augmentation_spec[key]:
                single_aug_list.append(self._get_single_augmentation(aug_name))
            
            # build a sequential augmenter
            final_aug_list.append(aug.SequentialAug(*single_aug_list))
        
        augmenter = aug.RandomAug(*final_aug_list, p=augmentation_spec['p'])
        return augmenter
    

    def _get_single_augmentation(self, aug_name):
        pointer_to_augmentation = getattr(aug, aug_name)
        if aug_name != 'identity':
            single_augmentation = aug.DynamicSingleAug(
                pointer_to_augmentation,
                discrete_arg=self.configs['augmentation']['parameters'][aug_name]
            )
        else:
            single_augmentation = aug.StaticSingleAug(pointer_to_augmentation)
        return single_augmentation
    

    def _create_cross_validation_iterator(self):
        
        # intra-subject iterate over each single subject independently
        cross_validation_iterator = []

        subjects_to_select = self.configs['train'][self.mode]['subjects']
        if subjects_to_select == 'all':
            subj_list = self._get_subject_list(self.configs['main']['database'])
        else:
            subj_list = subjects_to_select
        
        if self.mode == "intra-subject":
            cross_validation_iterator = [[[i], [i], [i]] for i in subj_list]
        elif self.mode == "inter-subject-loso":
            cross_validation_iterator = utils.create_loso_subject_split(subj_list)
        elif self.mode == "inter-subject-nlnso":
            cross_validation_iterator = utils.create_nested_kfold_subject_split(subj_list)

        return cross_validation_iterator


    def _get_subject_list(self, database_number):
        if database_number == 2:
            subj_list = [i for i in range(1, 41)]
        elif database_number == 3:
            subj_list = [i for i in range(1, 12)]
        elif database_number == 4:
            subj_list = [i for i in range(1, 11)]
        elif database_number == 6:
            subj_list = [i for i in range(1, 11)]
        elif database_number == 7:
            subj_list = [i for i in range(1, 23)] # exclude last two?
        elif database_number == 10:
            subj_list = [i for i in range(1, 46)]
        return subj_list
    
    def _create_dataloader(self, dataset, subjects, split='train'):

        database_string = f"DB{self.configs['main']['database']}"
        classes = self.configs['dataloading']['preloading'][database_string]['classes']
        if isinstance(classes, int):
            classes = [i for i in range(classes)]

        dataset_copy = copy.deepcopy(dataset)
        dataset_copy.select_samples_from_loaded(
            databases= [self.configs['main']['database']],
            subjects= subjects,
            repetitions= self.configs['train'][self.mode]['repetitions'][split],
            classes= classes,
        )
        
        batch_size = self.configs['train'][self.mode]['batch-size']
        shuffle = True if split=="train" else False

        dataloader = DataLoader(dataset_copy, batch_size=batch_size, shuffle=shuffle)
        return dataloader
    
    def _initialize_model(self):
        model_name = self.model
        model_to_init = getattr(models, model_name)
        model = model_to_init(**self.configs['model'][model_name])
        return model
    
    def _get_loss(self, loss_mode='train'):
        loss_name = self.configs['train'][self.mode]['loss'][loss_mode]['name']
        if hasattr(loss, loss_name):
            loss_to_init = getattr(loss, loss_name)
        else:
            loss_to_init = getattr(torch.nn, loss_name)
        
        args_to_pass = hasattr(
            self.configs['train'][self.mode]['loss'][loss_mode]['name'], 'args'
        )
        if args_to_pass:
            return loss_to_init(**self.configs['train'][self.mode]['loss'][loss_mode]['args'])
        else:
            return loss_to_init()
        
    def _get_optimizer(self, model):
        optim_name = self.configs['train'][self.mode]['optimizer']['name']
        optim_to_init = getattr(torch.optim, optim_name)
        optimizer = optim_to_init(
            model.parameters(),
            **self.configs['train'][self.mode]['optimizer']['args']
        )
        return optimizer
    
    def _evaluate_model(self, model, dataloader):
        model.to(device=self.device)
        model.eval()
        ground_truth = []
        logits = []
        with torch.no_grad():
            for (X1, X2), Y in dataloader:
                X1 = X1.to(self.device)
                if X2 is not None:
                    X2 = X2.to(self.device)
                Y = Y.to(device=self.device, dtype=torch.int64)
                ground_truth.append(Y)
                logits.append(model(X1, X2))
        
        ground_truth = torch.cat(ground_truth).cpu().numpy()
        logits = torch.cat(logits)
        predictions = torch.argmax(torch.softmax(logits, 1), dim=1)
        predictions = predictions.cpu().numpy()
        logits = logits.cpu().numpy()

        confusion_mat = confusion_matrix(ground_truth, predictions, normalize='true')*100
        accuracy = accuracy_score(ground_truth, predictions)
        accuracy_weighted = balanced_accuracy_score(ground_truth, predictions)
        f1_macro = f1_score(ground_truth, predictions, average='macro')
        f1_weighted = f1_score(ground_truth, predictions, average='weighted')
        cohen_kappa = cohen_kappa_score(ground_truth, predictions)
        matthews_correlation = matthews_corrcoef(ground_truth, predictions)

        result_dict = {
            "logits": logits,
            "predictions": predictions,
            "ground_truth": ground_truth,
            "confusion_matrix": confusion_mat,
            "accuracy": accuracy,
            "accuracy_weighted": accuracy_weighted,
            "f1_macro": f1_macro,
            "f1_weighted": f1_weighted,
            "cohen_kappa": cohen_kappa,
            "matthews_correlation": matthews_correlation,
        }

        return result_dict
    
    def _save_model(self, model, path):
        model.to(device='cpu')
        model.eval()
        torch.save(model.state_dict(), path)
    
    def _save_results(self, result, path):
        with open(path, 'wb') as f:
            pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)

def parse_args():
    parser = argparse.ArgumentParser(
        description='perform a model evaluation according to a given config file',
    )
    parser.add_argument('-c', '--config', type=str, default="configs/run.yaml")
    return parser.parse_args()          

def main(session_file):
    session_param = load_session_params(session_file.config)
    trainer = SessionTrainer(session_param)
    trainer.run_session()          

if __name__ == "__main__":
    main(parse_args())
    
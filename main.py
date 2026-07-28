# class training
import argparse
import copy
from joblib import dump
from pathlib import Path
import pickle
import os
import time

import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold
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
from src.handcrafted import extract_all_features_vec, extract_all_features_pt
from src import augmentation as aug
from src import models
from src import utils
from src import loss
from src import optimizers


class SessionTrainer(object):

    def __init__(self, config):

        self.configs = config
        
        # unpack main configs
        self.mode =  config['main']['mode']
        self.model = config['main']['model']
        self.database = config['main']['database']
        self.device = config['main']['device']


    def run_session(self):

        root_save_path = os.path.join(
            self.configs['paths']['results'],
            self.mode,
            f"DB{self.configs['main']['database']}"
        )
        Path(os.path.join(root_save_path, self.model, 'model_weights')).mkdir(parents=True, exist_ok=True)
        Path(os.path.join(root_save_path, self.model, 'performance_dict')).mkdir(parents=True, exist_ok=True)
        fold_name = 'fold' if 'nlnso' in self.mode else 'subject'

        root_log_path = os.path.join(
            self.configs['paths']['logs'],
            self.mode,
            f"DB{self.configs['main']['database']}",
            self.model
        )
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
            #if self.configs['main']['database'] == 10 and idx < 14:
            #    continue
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

            # if a random forest or a SVM should be trained,
            # call the specific pipeline and continue
            if self._is_machine_learning_model():

                start_training_time = time.time()

                Xtrain, Ytrain, Xtest, Ytest = self._create_train_test_set_for_ml(
                    train_dataloader, test_dataloader
                )
                model = self._train_ml(self.model, Xtrain, Ytrain)
                result_dict = self._evaluate_ml(model, Xtest, Ytest)

                end_training_time = time.time()
                if train_params_dict['verbose']:
                    print(f"training completed in {end_training_time - start_training_time:.2f} seconds")

                self._save_results(result_dict, result_save_path)
                self._save_model_ml(model, model_save_path)
                continue


            # used only in resnet1d because it overfit easily
            earlystopper = EarlyStopping(
                patience=train_params_dict['earlystopping']['patience']
            )

            model = self._initialize_model(train_dataloader)
            optimizer = self._get_optimizer(model)
            scheduler = self._get_scheduler(optimizer)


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
                lr_scheduler           = scheduler,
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

            if train_params_dict['earlystopping']['patience'] < train_params_dict['epochs']:
                if train_params_dict['verbose']:
                    print("restoring best weights")
                earlystopper.restore_best_weights(model)
            
            result_dict = self._evaluate_model(model, test_dataloader)
            result_dict['loss_history'] = loss_history

            model.to(device='cpu')
            model = model.eval()

            if train_params_dict['verbose']:
                print(f"balance accuracy: {result_dict['accuracy_weighted']:.3f}")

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
        
        # only intra-subject is used, others are left for transparency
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
        elif database_number == 7:
            subj_list = [i for i in range(1, 23)] # exclude last two?
        elif database_number == 10:
            subj_list = [
                10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
                20, 21, 22, 23, 24, 26, 27, 28, 29,
                30, 31, 32, 33, 34, 35, 36, 37, 38, 40,
                101, 102, 103, 104, 105, 106, 107, 109, 110, 112, 113
            ]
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
    
    def _initialize_model(self, dataloader=None):
        model_name = self.model
        model_to_init = getattr(models, model_name)
        if 'emgcrossformer' in model_name.lower():
            mean_hc, std_hc = self._extract_mean_and_std_handcrafted(dataloader)
            model = model_to_init(
                **self.configs['model'][model_name],
                mean_hc=mean_hc,
                std_hc=std_hc
            )
        else:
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
        
    def _get_scheduler(self, optimizer):
        scheduler_name = self.configs['train'][self.mode]['scheduler']['name']
        scheduler_to_init = getattr(torch.optim.lr_scheduler, scheduler_name)
        return scheduler_to_init(optimizer, **self.configs['train'][self.mode]['scheduler']['args'])

    def _get_optimizer(self, model):
        optim_name = self.configs['train'][self.mode]['optimizer']['name']
        if optim_name == 'Lamb':
            optim_to_init = getattr(optimizers, optim_name)
        else:
            optim_to_init = getattr(torch.optim, optim_name)
        
        if 'emgcrossformer' in self.model.lower():
            optim_args = self.configs['train'][self.mode]['optimizer']['args']
            base_lr = optim_args['lr']
            optim_dict = [
                {"params": [p for n, p in model.named_parameters() if "encoder" in n and p.requires_grad], "lr": base_lr},
                {"params": [p for n, p in model.named_parameters() if "encoder" not in n and p.requires_grad], "lr": base_lr/10},
            ]
            filtered = {k: v for k, v in optim_args.items() if k != 'lr'}
            optimizer = optim_to_init(optim_dict, **filtered)
        else:
            optimizer = optim_to_init(
                model.parameters(),
                **self.configs['train'][self.mode]['optimizer']['args']
            )
        return optimizer

    def _extract_mean_and_std_handcrafted(self, dataloader):
        Xtrain = None
        for Xi, Yi in dataloader:
            if Xtrain is None:
                if dataloader.dataset.split_upperarm_channels:
                    Xtrain = torch.cat((Xi[0].cpu(), Xi[1].cpu()), dim=1).numpy()
                else:
                    Xtrain = Xi[0].cpu().numpy()
            else:
                if dataloader.dataset.split_upperarm_channels:
                    Xtrain = np.concatenate((Xtrain, torch.cat((Xi[0].cpu(), Xi[1].cpu()), dim=1).numpy()))
                else:
                    Xtrain = np.concatenate((Xtrain, Xi[0].cpu().numpy()))
        Xfeat = extract_all_features_vec(Xtrain)
        mean_hc = torch.from_numpy(np.mean(Xfeat, axis=0))
        std_hc = torch.from_numpy(np.std(Xfeat, axis=0))
        return mean_hc, std_hc

    def _create_train_test_set_for_ml(self, dataloader_train, dataloader_test):
        
        Xtrain = None
        Ytrain = None
        for Xi, Yi in dataloader_train:

            if isinstance(Xi, torch.Tensor):
                Xi = Xi.cpu().numpy()
            else:
                Xi = torch.cat(Xi, dim=1).cpu().numpy()
            Yi = Yi.cpu().numpy().flatten()

            handfeat = extract_all_features_vec(Xi)
            
            if Xtrain is None:
                Xtrain = handfeat
                Ytrain = Yi
            else:
                Xtrain = np.concatenate((Xtrain, handfeat))
                Ytrain = np.concatenate((Ytrain, Yi))

        Xtest = None
        Ytest = None
        for Xi, Yi in dataloader_test:

            if isinstance(Xi, torch.Tensor):
                Xi = Xi.cpu().numpy()
            else:
                Xi = torch.cat(Xi, dim=1).cpu().numpy()
            Yi = Yi.cpu().numpy().flatten()
            handfeat = extract_all_features_vec(Xi)

            if Xtest is None:
                Xtest = handfeat
                Ytest = Yi
            else:
                Xtest = np.concatenate((Xtest, handfeat))
                Ytest = np.concatenate((Ytest, Yi))

        return Xtrain, Ytrain, Xtest, Ytest
    
    def _is_machine_learning_model(self):
        ml_model_list = [
            "RandomForestClassifier",
            "LogisticRegression",
            "SVC"
        ]
        return self.model in ml_model_list

    def _train_ml(self, model_name, Xtrain, Ytrain):

        if model_name == 'RandomForestClassifier':
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('rf', RandomForestClassifier(self.configs['model'][model_name]))
            ])
            param_grid = {
                'rf__n_estimators': [100, 200],
                'rf__max_depth': [None, 20, 30],
                'rf__min_samples_split': [2, 5, 10],
            }
        elif model_name == "SVC":
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('svc', SVC(random_state=42))
            ])
            param_grid = {
                'svc__C': [10, 100, 1000],
                'svc__gamma': [0.001, 0.0001],
                'svc__kernel': ["rbf"],
            }
        else:
            raise ValueError('Machine Learning model not supported')

        # Configure the Cross-Validation
        cv_strategy = StratifiedKFold(
            n_splits=4, shuffle=True, random_state=self.configs['main']['seed']
        )

        # Initialize GridSearchCV with the pipeline
        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            cv=cv_strategy,
            scoring='balanced_accuracy',  
            n_jobs=24,                    
            refit=True,
            verbose=0                     
        )
        
        grid_search.fit(Xtrain, Ytrain)
        return grid_search
    
    def _evaluate_ml(self, model, Xtest, Ytest):
        predictions = model.predict(Xtest)

        confusion_mat = confusion_matrix(Ytest, predictions, normalize='true')*100
        accuracy = accuracy_score(Ytest, predictions)
        accuracy_weighted = balanced_accuracy_score(Ytest, predictions)
        f1_macro = f1_score(Ytest, predictions, average='macro')
        f1_weighted = f1_score(Ytest, predictions, average='weighted')
        cohen_kappa = cohen_kappa_score(Ytest, predictions)
        matthews_correlation = matthews_corrcoef(Ytest, predictions)

        result_dict = {
            "logits": None,
            "predictions": predictions,
            "ground_truth": Ytest,
            "confusion_matrix": confusion_mat,
            "accuracy": accuracy,
            "accuracy_weighted": accuracy_weighted,
            "f1_macro": f1_macro,
            "f1_weighted": f1_weighted,
            "cohen_kappa": cohen_kappa,
            "matthews_correlation": matthews_correlation,
        }

        return result_dict

    def _evaluate_model(self, model, dataloader):
        model.to(device=self.device)
        model.eval()
        
        ground_truth = []
        logits = []
        
        with torch.no_grad():
            for X, Y in dataloader:
                
                if isinstance(X, torch.Tensor):
                    X = X.to(self.device)
                    logits.append(model(X))
                else:
                    X = [Xi.to(self.device) for Xi in X]
                    logits.append(model(*X))
                
                Y = Y.to(device=self.device, dtype=torch.int64)
                ground_truth.append(Y)
        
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
    
    def _save_model_ml(self, grid_obj, path):
        # need to extract the best fitter before saving the model
        # otherwise all gridsearch results will be stored
        best_estimator = grid_obj.best_estimator_
        out_file = Path(path).with_suffix(".pickle")
        dump(best_estimator, out_file, compress=5)

    def _save_results(self, result, path):
        with open(path, 'wb') as f:
            pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_session_params(filename):
    session_param = {}
    session_param['main'] = utils.load_yaml(filename)
    for key, yamlfile in session_param['main']['yaml'].items():
        session_param[key] = utils.load_yaml(yamlfile)
    return session_param


def parse_args():
    parser = argparse.ArgumentParser(
        description='perform a model evaluation according to a given config file',
    )
    parser.add_argument('-c', '--config', type=str, default="configs/run.yaml")
    return parser.parse_args()          


def main(session_file):
    session_param = load_session_params(session_file.config)
        
    # run a session with the same parameters on listed databases
    # useful for db2, db3, and db7, which have the same acquisition setup
    if isinstance(session_param['main']['database'], list):
        db_list = session_param['main']['database']
        for db in db_list: 
            session_param['main']['database'] = db
            trainer = SessionTrainer(session_param)
            trainer.run_session()
    else:
        trainer = SessionTrainer(session_param)
        trainer.run_session()          


if __name__ == "__main__":
    main(parse_args())
    
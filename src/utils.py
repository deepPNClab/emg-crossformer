import torch
import numpy as np
import math
import random
import yaml
from decimal import Decimal, ROUND_HALF_UP

def numpy_array_constructor(loader, node):
    data = loader.construct_sequence(node, deep=True)
    return np.array(data).astype(int)

yaml.SafeLoader.add_constructor("!ndarray", numpy_array_constructor)

def load_yaml(filename):
    with open(filename, "r") as file:
        content = yaml.safe_load(file)
    return content


def _reset_seed(seed):
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

def create_loso_subject_split(
    subj: int or list[int],
    validation_size_percentage: float = 0.2,
    start_with: int = 1,
    seed: int = 42, 
) -> list[list[int], list[int], list[int]]:
    
    # initialize list of subjects
    if isinstance(subj,list):
        subj_list = subj
        subj = len(subj_list)
    else:
        start_idx = start_with
        end_idx = start_idx + subj
        subj_list = [i for i in range(start_idx, end_idx)]
    
    list_diff = lambda l1,l2: [x for x in l1 if x not in l2]

    folds = len(subj_list)
    partition_list = [[[None],[None],[None]] for i in range(folds)]

    val_size = max(1, int(folds * validation_size_percentage))
    train_size = folds - val_size
    if train_size == 0:
        raise ValueError("Too few subjects for LOSO CV")
    
    for i in range(folds):
        partition_list[i][2] = [subj_list[i]]
        remaining_subjects = list_diff(subj_list, partition_list[i][2])
        random.shuffle(remaining_subjects)
        partition_list[i][0] = remaining_subjects[:train_size]
        partition_list[i][1] = remaining_subjects[train_size:]
    
    return partition_list
        
def _interpolate_nans(arr):
    arr_interp = arr.copy()
    n_channels, n_time = arr.shape
    
    for chan in range(n_channels):
        y = arr[chan]
        x = np.arange(len(y))
        mask = ~np.isnan(y)
        arr_interp[chan] = np.interp(x, x[mask], y[mask]) 
        
    return arr_interp

def create_nested_kfold_subject_split(
    subj: int or list[int], 
    folds: int = 5, 
    folds_nested: int = 4, 
    start_with: int = 1,
    seed: int = 42, 
) -> list[list[int], list[int], list[int]]:
    '''
    create_nested_kfold_subject_split creates a partition list to run a
    "nested subject-based k-fold cross validation". 

    Parameters
    ----------
    subj: int or list[int]
        The number of subjects of the dataset. It can be a list with the specific
        subject ids to use during the data partition.
    folds: int, optional
        The number of outer folds. It must be a positive integer. 
        Default = 10
    folds_nested: int, optional
        The number of inner folds. It must be a positive integer with value
        bigger than floor(subj-subj/folds).
        Default = 5
    start_with: int, optional
        The starting ID to use when creating the list of subject IDs. It will
        be considered only if subj is given as an integer. For example, if subj 
        is 10 and start_with is 5, the list of IDs to partition is 
        [5, 6, 7, 8, 9, 10, 11, 12, 13, 14].
        Default = 1
    seed: int, optional
        The seed to use during data partition. This will make results reproducible.
        Default = 42

    Returns
    -------
    partition_list: list
        The partition list. Each element in the list is a collection 
        of three lists, representing a specific partition. 
        The first contains the subjects IDs included in the training set,
        the second the subjects IDs included in the validation set,
        the third the subjects IDs included in the test set.
        Note that the length of the partition_list is outer_folds*inner_folds,
        and the partition at index i refers to the 
        mod(i+1, inner_folds) inner fold of the ceil((i+1)/outer_folds) outer fold.
    
    '''
    # initialize list of subjects
    if isinstance(subj,list):
        subj_list = subj
        subj = len(subj_list)
    else:
        start_idx = start_with
        end_idx = start_idx + subj
        subj_list = [i for i in range(start_idx, end_idx)]
    
    if folds>subj:
        raise ValueError('Number of folds cannot be greater than the number of subjects')
    if folds_nested > math.floor(subj-subj/folds):
        raise ValueError(
            '''
            Number of nested folds cannot be greater than the number of subjects 
            minus the number of subject in the test fold, so you must satisfy 
            ceil(subjects - subj/folds) > folds_nested
            ''' 
        )

    # to calculate list diffs by preserving order we will use this lambda function
    list_diff = lambda l1,l2: [x for x in l1 if x not in l2]
    
    # preallocate list of split. Each split is represented by three list:
    # the first for train, the second for validation, the third for test
    partition_list = [[[None],[None],[None]] for i in range(folds*folds_nested)]

    # shuffle list according to given seed
    random.seed(seed)
    random.shuffle(subj_list)
    subj_list_set = set(subj_list)
    
    # initialize test counter to provide a simple way 
    # to create splits with a similar size
    prt_cnt = 0
    tst_cnt = 0
    for i in range(folds):
        
        # each nested fold share the same test set so we initialize it outside the 
        # second loop the best way to create test sets is to slide along the 
        # shuffled list, then get the remaining subject for the next for loop
        tst_to_add = Decimal((subj-tst_cnt)/(folds-i))
        tst_to_add = int(tst_to_add.to_integral_value(rounding=ROUND_HALF_UP))
        tst_id = subj_list[tst_cnt:(tst_cnt+tst_to_add)]
        tst_cnt += tst_to_add

        # extract list of remaining subjects for the creation of the train/val split
        val_cnt = 0
        subj_left = list_diff(subj_list,tst_id)
        subj_left_set = set(subj_left)
        Nleft = len(subj_left)
        for k in range(folds_nested):

            # we need to create a train and validation from the remaining subjects 
            # the best way to do it is to create the validation by sliding along 
            # the list of remaining subjects
            val_to_add = Decimal((Nleft-val_cnt)/(folds_nested-k))
            val_to_add = int(val_to_add.to_integral_value(rounding=ROUND_HALF_UP))
            val_id = subj_left[val_cnt:(val_cnt+val_to_add)]
            val_cnt += val_to_add

            # finally we create the last
            trn_id = subj_left_set.difference(set(val_id))

            #assign everything
            partition_list[prt_cnt][0]=list(trn_id)
            partition_list[prt_cnt][1]=list(val_id)
            partition_list[prt_cnt][2]=list(tst_id)
            prt_cnt += 1

    return partition_list
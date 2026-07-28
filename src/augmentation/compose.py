# Taken from selfEEG's source code

from __future__ import annotations

import copy
import inspect
import random
from typing import Any, Dict

import numpy as np
from numpy.typing import ArrayLike

__all__ = [
    "CircularAug",
    "DynamicSingleAug",
    "RandomAug",
    "SequentialAug",
    "StaticSingleAug",
]


class StaticSingleAug:
    """
    Single static augmentation with preset arguments.
    
    `StaticSingleAug` performs one data augmentation where arguments are
    predefined at initialization. No random selection occurs. Multiple
    sets of arguments can be provided; they are used sequentially in a
    circular manner, restarting from the first set after the last.
    
    Call the instantiated class to apply the augmentation (see example).
    
    Parameters
    ----------
    augmentation : function
        Augmentation function to apply. The first argument must be the element to augment.
    
    arguments : list, dict, or list[list or dict], optional
        Arguments for the augmentation function:
            1. None: use function defaults.
            2. list: called as `augmentation(x, *arguments)`.
            3. dict: called as `augmentation(x, **arguments)`.
            4. list of lists/dicts: multiple argument sets applied sequentially and cyclically.
        Default is None.
    
    Methods
    -------
    perform_augmentation(X: ArrayLike)
        Apply the augmentation with the current argument set.
        `__call__()` invokes this method.
    """

    def __init__(
        self,
        augmentation: "function",
        arguments: list or dict or list[list or dict] = None
    ):

        if not (inspect.isfunction(augmentation) or inspect.isbuiltin(augmentation)):
            raise ValueError("augmentation must be a function to call")
        else:
            self.augmentation = augmentation

        self.arguments = arguments
        self.counter = 0
        self.maxcounter = 0
        self.multipleStaticArguments = False
        if arguments != None:
            if all(isinstance(i, list) or isinstance(i, dict) for i in arguments):
                self.multipleStaticArguments = True
                self.maxcounter = len(arguments)

    def perform_augmentation(self, X: ArrayLike) -> ArrayLike:

        if self.multipleStaticArguments:
            argument = self.arguments[self.counter]
            if isinstance(argument, list):
                Xaug = self.augmentation(X, *argument)
            else:
                Xaug = self.augmentation(X, **argument)

            self.counter += 1
            if self.counter == self.maxcounter:
                self.counter = 0
        else:
            if self.arguments == None:
                Xaug = self.augmentation(X)
            elif isinstance(self.arguments, list):
                Xaug = self.augmentation(X, *self.arguments)
            else:
                Xaug = self.augmentation(X, **self.arguments)

        return Xaug

    def __call__(self, X):
        return self.perform_augmentation(X)


class DynamicSingleAug:
    """
    Single augmentation with randomly chosen arguments.
    
    `DynamicSingleAug` applies one data augmentation where arguments are
    randomly sampled from discrete sets or continuous ranges at each call.
    Call the instantiated class to apply the augmentation.
    
    Parameters
    ----------
    augmentation : function
        Augmentation function to apply. The first argument must be the element to augment.
    
    discrete_arg : dict, optional
        Arguments chosen from discrete sets. Keys are argument names, values are
        lists of possible values. Single values are automatically converted to a list.
        Default is None.
    
    range_arg : dict, optional
        Arguments chosen from continuous ranges. Keys are argument names, values are
        two-element lists specifying [min, max]. Default is None.
    
    range_type : dict or list, optional
        Specifies if continuous arguments should be integers. 
            - dict: keys match `range_arg`, values True/'int' if integer conversion is needed.
            - list: order matches iteration of `range_arg` keys.
            - None: all continuous arguments treated as integers. Default is None.
    
    Methods
    -------
    perform_augmentation(x: ArrayLike)
        Apply the augmentation with randomly chosen arguments. `__call__()` invokes this method.
    
    Notes
    -----
    At least one of `discrete_arg` or `range_arg` must be provided. 
    If all arguments are fixed, consider using `StaticSingleAug` instead.
    """

    def __init__(
        self,
        augmentation,
        discrete_arg: Dict[str, Any] = None,
        range_arg: Dict[str, list[int or float, int or float]] = None,
        range_type: Dict[str, str or bool] or list[str or bool] = None,
    ):

        # set augmentation function
        if not (inspect.isfunction(augmentation) or inspect.isbuiltin(augmentation)):
            raise ValueError("augmentation must be a function to call")
        else:
            self.augmentation = augmentation

        # get function argument name
        self.argnames = inspect.getfullargspec(augmentation)[0][1:]

        # check if given discrete_arg keys are actually augmentation arguments
        self.discrete_arg = None
        if discrete_arg != None:
            if isinstance(discrete_arg, dict):
                if all(i in self.argnames for i in discrete_arg):
                    self.discrete_arg = discrete_arg
                else:
                    raise ValueError(
                        "keys of discrete_arg argument must be the "
                        "argument of the augmentation fun"
                    )
            else:
                raise ValueError("discrete_arg must be a dictionary")

        # check if given range_arg keys are actually augmentation arguments
        # also check if values are two element list
        self.range_arg = None
        if range_arg != None:
            if isinstance(range_arg, dict):
                if all(i in self.argnames for i in range_arg):
                    if all((isinstance(i, list) and len(i) == 2) for i in range_arg.values()):
                        self.range_arg = range_arg
                    else:
                        raise ValueError(
                            "range_arg values must be a length 2 " "list with min and max range"
                        )
                else:
                    raise ValueError(
                        "keys of range_arg argument must be the "
                        "argument of the augmentation function."
                    )
                for i in range_arg:
                    if not (isinstance(range_arg[i], list)):
                        range_arg[i] = [range_arg[i]]
            else:
                raise ValueError("range_arg must be a dictionary")

        # check if range_types keys are the same as range_args
        self.range_type = None
        if range_type != None:
            if isinstance(range_type, dict):
                if range_type.keys() == range_arg.keys():
                    self.range_type = range_type
                else:
                    raise ValueError("keys of range_type must be the same as range_arg")
            elif isinstance(range_type, list):
                if len(range_type) == len(self.range_arg):
                    self.range_type = range_type
                else:
                    raise ValueError("range_type must have the same length as range_args")
            else:
                raise ValueError("discrete_arg must be a dictionary or a list")
        else:
            if self.range_arg != None:
                self.range_type = [True] * len(self.range_arg)

        self.is_range_type_dict = True if isinstance(self.range_type, dict) else False

        self.given_arg = list(self.discrete_arg) if self.discrete_arg != None else []
        self.given_arg += list(self.range_arg) if self.range_arg != None else []

    def perform_augmentation(self, X: ArrayLike) -> ArrayLike:
        arguments = {i: None for i in self.given_arg}
        if self.discrete_arg != None:
            for i in self.discrete_arg:
                if isinstance(self.discrete_arg[i], list):
                    arguments[i] = random.choice(self.discrete_arg[i])  # nosec
                else:
                    arguments[i] = self.discrete_arg[i]

        cnt = 0  # counter if range_type is a list, it's a sort of enumerate
        if self.range_arg != None:
            for i in self.range_arg.keys():
                arguments[i] = random.uniform(self.range_arg[i][0], self.range_arg[i][1])  # nosec
                if self.is_range_type_dict:
                    if self.range_type[i] in ["int", True]:
                        arguments[i] = int(arguments[i])
                else:
                    if self.range_type[cnt] in ["int", True]:
                        arguments[i] = int(arguments[i])
                    cnt += 1

        Xaug = self.augmentation(X, **arguments)
        return Xaug

    def __call__(self, X):
        return self.perform_augmentation(X)


class SequentialAug:
    """
    Apply multiple augmentations sequentially.
    
    `SequentialAug` applies a sequence of augmentations in the specified
    order. All augmentations are called in sequence; no random selection
    between them occurs. Call the instantiated class to perform the sequence.
    
    Parameters
    ----------
    *augmentations : callable
        Sequence of augmentations to apply at each call. Each callable must accept
        the element to augment as the first argument. Recommended to use
        `StaticSingleAug` or `DynamicSingleAug` instances.
    
    Notes
    -----
    - For external augmentations, ensure the function returns a single output
      to pass to the next augmentation in the sequence.
    - `RandomAug` instances with `return_index=True` are automatically handled
      by creating an internal deepcopy with `return_index=False`.
    
    Methods
    -------
    perform_augmentation(X: ArrayLike)
        Apply the augmentations in order. `__call__()` invokes this method.
    """

    def __init__(self, *augmentations):
        self.augs = [item for item in augmentations]
        self._search_for_random_aug_with_index()

    def perform_augmentation(self, X: ArrayLike) -> ArrayLike:
        Xaugs = self.augs[0](X)
        for i in range(1, len(self.augs)):
            Xaugs = self.augs[i](Xaugs)
        return Xaugs

    def __call__(self, X):
        return self.perform_augmentation(X)

    def _search_for_random_aug_with_index(self):
        for idx, item in enumerate(self.augs):
            if isinstance(item, RandomAug):
                if self.augs[idx].return_index == True:
                    self.augs[idx] = copy.deepcopy(item)
                    self.augs[idx].return_index = False
            elif isinstance(item, SequentialAug):
                item._search_for_random_aug_with_index()


class CircularAug:
    """
    Sequentially call a list of augmenters in a circular order.
    
    `CircularAug` applies augmenters from a provided sequence one at a time,
    cycling back to the first after the last. Call the instantiated class to
    apply the next augmenter in sequence.
    
    Parameters
    ----------
    *augmentations : callable
        List of augmenters to apply. Each callable must accept the element to
        augment as the first argument. Recommended to use `StaticSingleAug`
        or `DynamicSingleAug` instances.
    
    Notes
    -----
    - `RandomAug` instances with `return_index=True` are automatically handled
      by creating an internal deepcopy with `return_index=False`.
    
    Methods
    -------
    perform_augmentation(X: ArrayLike)
        Apply the next augmenter in the circular sequence. `__call__()` invokes this method.
    """

    def __init__(self, *augmentations):
        self.augs = [item for item in augmentations]
        self._augcnt = 0
        self._augnumber = len(self.augs)
        self._search_for_random_aug_with_index()

    def perform_augmentation(self, X: ArrayLike) -> ArrayLike:
        Xaugs = self.augs[self._augcnt](X)
        self._update_counter()
        return Xaugs

    def __call__(self, X):
        return self.perform_augmentation(X)

    def _update_counter(self):
        self._augcnt += 1
        if self._augcnt == self._augnumber:
            self._augcnt = 0

    def _search_for_random_aug_with_index(self):
        for idx, item in enumerate(self.augs):
            if isinstance(item, RandomAug):
                if self.augs[idx].return_index == True:
                    self.augs[idx] = copy.deepcopy(item)
                    self.augs[idx].return_index = False
            elif isinstance(item, SequentialAug):
                item._search_for_random_aug_with_index()


class RandomAug:
    """
    Randomly apply one augmentation from a given set.
    
    `RandomAug` selects and applies one augmenter from a provided set
    at each call. Call the instantiated class to perform the random augmentation.
    
    Parameters
    ----------
    *augmentations : callable
        Set of augmenters to choose from. Each callable must accept the ArrayLike
        object to augment as the first argument. Recommended to use
        `StaticSingleAug` or `DynamicSingleAug` instances.
    
    p : 1D ArrayLike, optional
        Weights for selecting each augmentation. Higher values increase the probability
        of selection. Values are automatically normalized to sum 1. Default is None
        (equal probability).
    
    return_index : bool, optional
        If True, return the index of the selected augmenter along with the output.
        Default is False.
    
    Methods
    -------
    perform_augmentation(X: ArrayLike)
        Apply a randomly selected augmentation. `__call__()` invokes this method.
    """

    def __init__(self, *augmentations, p=None, return_index=False):

        self.augs = [item for item in augmentations]
        self.N = len(self.augs)
        self.p = p
        self.return_index = return_index
        if p is not None:
            if len(p) != self.N:
                raise ValueError("length of p does not match the number of augmentations")
            self.p = np.array(p) + 0.0
            self.p /= np.sum(p)
        self.nprange_ = np.arange(0, self.N)

    def perform_augmentation(self, X):
        if self.p is None:
            idx = random.randint(0, self.N - 1)  # nosec
        else:
            idx = np.random.choice(self.nprange_, p=self.p)
        Xaugs = self.augs[idx](X)
        if self.return_index:
            return Xaugs, idx
        else:
            return Xaugs

    def __call__(self, X):
        return self.perform_augmentation(X)

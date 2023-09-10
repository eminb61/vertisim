import scipy.stats as stats
from typing import Dict, Union
from utils.units import sec_to_ms
from utils.helpers import set_seed
import time
import random
import numpy as np

# def pick_number(population, probabilities):
#     """
#     Picks a number from a distribution given population and probabilities.
#     :param population: np.ndarray of values in the distribution
#     :param probabilities: np.ndarray of probabilities of values in the distribution
#     :return:
#     """
#     time = random.choices(population, probabilities)[0]
#     time_sec = round(max(0, time))
#     return sec_to_ms(time_sec)


class DistributionGenerator:
    def __init__(self, distribution_params: Dict, max_val_in_dist: Union[float, int]):
        self.distribution_params = distribution_params
        self.max_val_in_dist = max_val_in_dist
        set_seed(seed=int(time.time() % 1 *1000000))
        # set_seed()
        self.distribution = getattr(stats, self.distribution_params['distribution_name'])
        # self.population, self.probabilities = self.generate_distribution()

    # def generate_distribution(self) -> int:
    #     """
    #     Generates a distribution given distribution name and parameters.
    #     :param distribution_params
    #     :param max_val_in_dist
    #     :return:
    #     population: np.ndarray of values in the distribution
    #     probabilities: np.ndarray of probabilities of values in the distribution
    #     """
    #     return self.distribution.rvs(**self.distribution_params['parameters'], size=1)[0]

    def pick_number_from_distribution(self):
        """
        Picks a number from the distribution.
        :return:
        """
        time_ = self.distribution.rvs(**self.distribution_params['parameters'], size=1)[0]
        # set_seed(seed=int(time.time_ns()/100000000))
        # time_ = np.random.exponential(**self.distribution_params['parameters'], size=1)[0]
        # print(time_)
        return round(max(0, time_))




# def pick_number(population, probabilities):
#     """
#     Picks a number from a distribution given population and probabilities.
#     :param population: np.ndarray of values in the distribution
#     :param probabilities: np.ndarray of probabilities of values in the distribution
#     :return:
#     """
#     time = random.choices(population, probabilities)[0]
#     time_sec = round(max(0, time))
#     return sec_to_ms(time_sec)
# 
# 
# class DistributionGenerator:
#     def __init__(self, distribution_params: Dict, max_val_in_dist: Union[float, int], distribution_type: str):
#         self.distribution_params = distribution_params
#         self.max_val_in_dist = max_val_in_dist
#         self.distribution_type = distribution_type
#         self.population, self.probabilities = self.generate_distribution()
# 
#     def generate_distribution(self) -> [np.ndarray, np.ndarray]:
#         """
#         Generates a distribution given distribution name and parameters.
#         :param distribution_params
#         :param max_val_in_dist
#         :return:
#         population: np.ndarray of values in the distribution
#         probabilities: np.ndarray of probabilities of values in the distribution
#         """
#         dist = getattr(stats, self.distribution_params['distribution_name'])
#         population = np.linspace(0, self.max_val_in_dist, 1000)
#         try:
#             if self.distribution_type == 'discrete':
#                 probabilities = dist.pmf(x=population, **self.distribution_params['distribution_params'])
#             elif self.distribution_type == 'continuous':
#                 probabilities = dist.pdf(x=population, **self.distribution_params['distribution_params'])
#             return population, probabilities
#         except TypeError as e:
#             raise TypeError("Distribution parameters are not correct. Please check distribution type") from e
# 
#     def pick_number_from_distribution(self):
#         """
#         Picks a number from the distribution.
#         :return:
#         """
#         return pick_number(self.population, self.probabilities)
import numpy as np
from typing import Union
import math

def poisson_log_pmf(k: Union[int, np.ndarray], rate: float) -> Union[float, np.ndarray]:
    """
    k: A discrete instance or an array of discrete instances
    rate: poisson rate parameter (lambda)

    return the log pmf value for instances k given the rate
    """
    if np.isscalar(k):
        return np.log(rate) * k - rate - np.log(math.factorial(k))
    else:
        log_p = np.zeros(len(k))
        for i,instance in enumerate(k):
            log_p[i] = np.log(rate) * instance - rate - np.log(math.factorial(instance))
    return log_p


def possion_analytic_mle(samples):
    """
    samples: set of univariate discrete observations

    return: the rate that maximizes the likelihood
    """
    mean = None
    mean = np.mean(samples)
    return mean

def possion_confidence_interval(lambda_mle, n, alpha=0.05):
    """
    lambda_mle: an MLE for the rate parameter (lambda) in a Poisson distribution
    n: the number of samples used to estimate lambda_mle
    alpha: the significance level for the confidence interval (typically small value like 0.05)
 
    return: a tuple (lower_bound, upper_bound) representing the confidence interval
    """
    # Use norm.ppf to compute the inverse of the normal CDF
    from scipy.stats import norm

    z = norm.ppf(1-alpha/2)
    std_error = np.sqrt(lambda_mle) / np.sqrt(n)
    lower_bound = lambda_mle - z * std_error / np.sqrt(n)
    upper_bound = lambda_mle + z * std_error / np.sqrt(n)
    return lower_bound, upper_bound

def get_poisson_log_likelihoods(samples, rates):
    """
    samples: set of univariate discrete observations
    rates: an iterable of rates to calculate log-likelihood by.

    return: 1d numpy array, where each value represent that log-likelihood value of rates[i]
    """
    likelihoods = np.zeros(len(rates))
    for i, rate in enumerate(rates):
        likelihoods[i] = np.sum(poisson_log_pmf(samples, rate))
    return likelihoods

class conditional_independence():

    def __init__(self):

        # You need to fill the None value with *valid* probabilities
        self.X = {0: 0.3, 1: 0.7}  # P(X=x)
        self.Y = {0: 0.3, 1: 0.7}  # P(Y=y)
        self.C = {0: 0.5, 1: 0.5}  # P(C=c)

        self.X_Y = {
            (0, 0): 0.1,
            (0, 1): 0.2,
            (1, 0): 0.2,
            (1, 1): 0.5
        }  # P(X=x, Y=y)

        self.X_C = {
            (0, 0): 0.2,
            (0, 1): 0.1,
            (1, 0): 0.3,
            (1, 1): 0.4
        }  # P(X=x, C=c)

        self.Y_C = {
            (0, 0): 0.2,
            (0, 1): 0.1,
            (1, 0): 0.3,
            (1, 1): 0.4
        }  # P(Y=y, C=c)

        self.X_Y_C = {
            (0, 0, 0): (self.X_C[0, 0] / self.C[0]) * (self.Y_C[0, 0] / self.C[0]),
            (0, 0, 1): (self.X_C[0, 1] / self.C[1]) * (self.Y_C[0, 1] / self.C[1]),
            (0, 1, 0): (self.X_C[0, 0] / self.C[0]) * (self.Y_C[1, 0] / self.C[0]),
            (0, 1, 1): (self.X_C[0, 1] / self.C[1]) * (self.Y_C[1, 1] / self.C[1]),
            (1, 0, 0): (self.X_C[1, 0] / self.C[0]) * (self.Y_C[0, 0] / self.C[0]),
            (1, 0, 1): (self.X_C[1, 1] / self.C[1]) * (self.Y_C[0, 1] / self.C[1]),
            (1, 1, 0): (self.X_C[1, 0] / self.C[0]) * (self.Y_C[1, 0] / self.C[0]),
            (1, 1, 1): (self.X_C[1, 1] / self.C[1]) * (self.Y_C[1, 1] / self.C[1]),
        }  # P(X=x, Y=y, C=c)

    def is_X_Y_dependent(self):
        """
        return True iff X and Y are depndendent
        """
        X = self.X
        Y = self.Y
        X_Y = self.X_Y
        for i in X:
            for j in Y:
                if X_Y[i,j] != X[i] * Y[j]:
                    return True
        return False

    def is_X_Y_given_C_independent(self):
        """
        return True iff X_given_C and Y_given_C are indepndependent
        """
        X = self.X
        Y = self.Y
        C = self.C
        X_C = self.X_C
        Y_C = self.Y_C
        X_Y_C = self.X_Y_C
        for i in X:
            for j in Y:
                for k in C:
                    if X_Y_C[i,j,k] != (X_C[i,k] / C[k]) * (Y_C[j,k] / C[k]):
                        return False
        return True


def normal_pdf(x, mean, std):
    """
    Calculate normal desnity function for a given x, mean and standrad deviation.
 
    Input:
    - x: A value we want to compute the distribution for.
    - mean: The mean value of the distribution.
    - std:  The standard deviation of the distribution.
 
    Returns the normal distribution pdf according to the given mean and std for the given x.    
    """
    p = None
    p = (1 / (std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mean) / std) ** 2)
    return p

class NaiveNormalClassDistribution():
    def __init__(self, dataset, class_value):
        """
        A class which encapsulates information on the feature-specific
        class conditional distributions for a given class label.
        Each of these distributions is a univariate normal distribution with
        separate parameters (mean and std).
        These distributions are fit to specified training data.
        
        Input
        - dataset: The training dataset as a 2d numpy array, assuming the class label is the last column
        - class_value : The class label to calculate the class conditionals for.
        """
        self.dataset = dataset
        self.class_value = class_value
        self.num_features = dataset.shape[1] - 1
        self.dataset_class = dataset[dataset[:, -1] == class_value]
        
        self.mean = np.mean(self.dataset_class[:, :-1], axis=0)
        self.std = np.std(self.dataset_class[:, :-1], axis=0,ddof=1)
        
        self.prior = len(self.dataset_class) / len(dataset)
    
    def get_prior(self):
        """
        Returns the prior porbability of the class, as computed from the training data.
        """
        return self.prior
    
    def get_instance_likelihood(self, x):
        """
        Returns the likelihood of the instance given the class label according to
        the feature-specific classc conditionals fitted to the training data.
        """
        likelihood = 1.0
        for i in range(self.num_features):
            likelihood *= normal_pdf(x[i], self.mean[i], self.std[i])
        return likelihood
    
    def get_instance_joint_prob(self, x):
        """
        Returns the joint probability of the input instance (x) and the class label.
        """
        joint_prob = None
        joint_prob = self.get_prior() * self.get_instance_likelihood(x)
        return joint_prob

class MAPClassifier():
    def __init__(self, ccd0 , ccd1):
        """
        A Maximum a posteriori classifier. 
        This class holds a ClassDistribution object (either NaiveNormal or MultiNormal)
        for each of the two class labels (0 and 1). 
        Using these objects it predicts class labels for input instances using the MAP rule.
    
        Input
            - ccd0 : A ClassDistribution object for class label 0.
            - ccd1 : A ClassDistribution object for class label 1.
        """
        self.ccd0 = ccd0
        self.ccd1 = ccd1

    def predict(self, x):
        """
        Predicts the instance class using the 2 distribution objects given in the object constructor.
    
        Input
            - An instance to predict.
        Output
            - 0 if the posterior probability of class 0 is higher and 1 otherwise.
        """
        pred = None
        if self.ccd0.get_instance_joint_prob(x) > self.ccd1.get_instance_joint_prob(x):
            pred = 0
        else:
            pred = 1
        return pred

    
def multi_normal_pdf(x, mean, cov):
    """
    Calculate multivariate normal desnity function under specified mean vector
    and covariance matrix for a given x.
 
    Input:
    - x: A value we want to compute the distribution for.
    - mean: The mean vector of the distribution.
    - cov:  The covariance matrix of the distribution.
 
    Returns the normal distribution pdf according to the given mean and var for the given x.    
    """
    pdf = None
    d = len(mean)
    pdf = (1 / ((2 * np.pi) ** (d/2) * np.linalg.det(cov) ** 0.5)) * np.exp(-0.5 * (x - mean) @ np.linalg.inv(cov) @ (x - mean))
    return pdf

class MultiNormalClassDistribution():

    def __init__(self, dataset, class_value):
        """
        A class which encapsulate the multivariate normal distribution
        representing the class conditional distribution for a given class label.
        The mean and cov matrix should be computed from a given training data set
        (You can use the numpy function np.cov to compute the sample covarianve matrix).
        
        Input
        - dataset: The dataset as a numpy array
        - class_value : The class label to calculate the parameters for.
        """
        self.dataset = dataset
        self.class_value = class_value
        self.dataset_class = dataset[dataset[:, -1] == class_value]
        self.mean = np.mean(self.dataset_class[:, :-1], axis=0)
        self.cov = np.cov(self.dataset_class[:, :-1], rowvar=False)
        self.prior = len(self.dataset_class) / len(dataset)
        
        
    def get_prior(self):
        """
        Returns the prior porbability of the class, as computed from the training data.
        """
        return self.prior
    
    def get_instance_likelihood(self, x):
        """
        Returns the likelihood of the instance given the class label according to
        the multivariate classc conditionals fitted to the training data.
        """
        likelihood = None
        likelihood = multi_normal_pdf(x, self.mean, self.cov)
        return likelihood
    
    def get_instance_joint_prob(self, x):
        """
        Returns the joint probability of the input instance (x) and the class label.
        """
        joint_prob = None
        joint_prob = self.get_prior() * self.get_instance_likelihood(x)
        return joint_prob



def compute_accuracy(test_set, map_classifier):
    """
    Compute the accuracy of a given MAP classifier on a given test set.
    
    Input
        - test_set: The test data (Numpy array) on which to compute the accuracy. The class label is the last column
        - map_classifier : A MAPClassifier object that predicits the class label from a feature vector.
        
    Ouput
        - Accuracy = #Correctly Classified / number of test samples
    """
    acc = 0
    for i in range(len(test_set)):
       x = test_set[i, :-1]
       y = test_set[i, -1]
       if map_classifier.predict(x) == y:
           acc += 1
    acc /= len(test_set)
    return acc

class DiscreteNBClassDistribution():
    def __init__(self, dataset, class_value):
        """
        A class which encapsulate the probabilites for a discrete naive bayes
        class conditional distribution for a given class label.
        The probabilites of each feature-specific class conditional
        are computed with laplace smoothing.
        
        Input
        - dataset: The dataset as a numpy array
        - class_value : The class label to calculate the probabilities for.
        """
        self.dataset = dataset
        self.class_value = class_value
        self.dataset_class = dataset[dataset[:, -1] == class_value]
        self.prior = len(self.dataset_class) / len(dataset)
        self.num_features = dataset.shape[1] - 1
        
    
    def get_prior(self):
        """
        Returns the prior porbability of the class, as computed from the training data.
        """
        return self.prior
    
    def get_instance_likelihood(self, x):
        """
        Returns the likelihood of the instance given the class label according to
        the product of feature-specific discrete class conditionals fitted to the training data.
        Uses Laplace smoothing to avoid zero probabilities.
        """
        likelihood = 1.0
        for i in range(self.num_features):
            feature_values = self.dataset[:, i]
            unique_values = np.unique(feature_values)
            value_count = np.sum(self.dataset_class[:, i] == x[i])
            smoothed_prob = (value_count + 1) / (len(self.dataset_class) + len(unique_values))
            likelihood *= smoothed_prob
        return likelihood
    
    
    
    def get_instance_joint_prob(self, x):
        """
        Returns the joint probability of the input instance (x) and the class label.
        """
        joint_prob = self.get_prior() * self.get_instance_likelihood(x)
        return joint_prob

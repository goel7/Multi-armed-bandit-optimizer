import random
import numpy as np
from tqdm import tqdm
import sys
import os

class MABSimulator(object):

  def __init__(
      self, # Reference to object
      bandit_probs, # List
      bandit_methods, # List[BanditMethod]
      bandit_type="bernoulli", # str
      num_simulations=10,
      num_trials=1000,
      seed=3,
      output_path="./"

  ):
    self.num_trials=num_trials
    self.output_path=output_path
    self.num_simulations=num_simulations
    self.bandit_probs = bandit_probs # True bandit probabilities
    self.optimal_bandit = np.argmax(self.bandit_probs)
    self.bandit_type = bandit_type
    self.num_bandits = len(bandit_probs)
    self.bandit_methods = bandit_methods
    # self.bandit_parameters = [] # Parameter for each individual bandit
    # self.times_chosen = [0] * num_bandits # Stores no. of times each bandit has been chosen
    self.num_bandit_methods = len(bandit_methods)
    self.experiment_columns = [
      "simulation",
      "trial",
      "bandit_method",
      "chosen_bandit",
      "bandit_reward",
      "regret",
    ]
    self.experiment_log = []
    self.seed=seed
    self.set_random_seed() # Seeds RNG

  def set_random_seed(self):
    np.random.seed(self.seed)

  def reset_bandit_methods(self):
    for method in self.bandit_methods:
      method.reset()

  # Assume 3 bandits (i.e. slot machines)
  # You have 5 buckets of quarters (100 quarters each)
  # You then have 5 simulations, each with 100 trials
  def simulate(self):
    bandit_methods = self.bandit_methods
    optimal_bandit = self.optimal_bandit

    # Iterate over all our simulations
    for simulation in tqdm(range(self.num_simulations)):
      # Reset bandit methods - can't have them remember previous games
      self.reset_bandit_methods()
      # Iterate through all of the trails
      for trial in range(self.num_trials):

        # Getting the bandit reward for ALL BANDITS (but can't see)
        bandit_rewards = self.get_bandit_rewards()

        optimal_bandit_reward = bandit_rewards[optimal_bandit]

        for bandit_method in bandit_methods:
          # print(bandit_method)

          # Choosing a bandit
          bandit_id = bandit_method.predict_bandit()
          # print(bandit_id)

          # Get our reward for our CHOSEN BANDIT
          bandit_reward = bandit_rewards[bandit_id]
          regret = optimal_bandit_reward - bandit_reward

          # Update bandit parameters
          bandit_method.update_parameters(bandit_id, bandit_reward)

          # Updating our experiment log
          self.experiment_log.append(
              (
                  simulation,
                  trial,
                  bandit_method.bandit_name,
                  bandit_id,
                  bandit_reward,
                  regret,
              )
          )
        # print("====="*4)

  def add_trial_to_log(
      self, simulation, trial, bandit_method,
      bandit_id, bandit_reward, optimal_bandit_reward):
    # Adds experimental trial to log
    self.experiment_log.append(
              {
                  "simulation":simulation,
                  "trial": trial,
                  "bandit_method": bandit_method.bandit_name,
                  "chosen_bandit": bandit_id,
                  "bandit_reward": bandit_reward,
                  "regret": self.calculate_regret(
                      bandit_reward, # DEBUG: changed from reward to bandit_reward
                      optimal_bandit_reward,
                  )
              }
          )

  def get_bandit_rewards(self):
    rand_num = np.random.rand(self.num_bandits) # random number [0,1] for each bandit
    # e.g. rand_num [0.2123, 0.5439, 0.91]
    # and bandit_probs = [0.3, 0.1, 0.95]
    # Output: [1, 0, 1]
    return (rand_num < self.bandit_probs).astype(int)

  def calculate_regret(self, reward, optimal_bandit_reward):
    return optimal_bandit_reward - reward

  def save_log(self):
    if len(self.experiment_log) == 0:
      return

    os.makedirs(self.output_path, exist_ok=True)
    self.experiment_df = pd.DataFrame(
        self.experiment_log,
        columns=self.experiment_columns,
    )
    self.experiment_df.to_csv(
        f"{self.output_path}/output.csv",index=False)
        # self note: change name ^^ here when new experiment

  def save_bandit_methods(self):
    for bandit_method in self.bandit_methods:
      bandit_method.save(
          f"{self.output_path}/{bandit_method.bandit_name}.pkl"
      )




class BanditMethod(object):
  # Base class for all bandit methods

  def __init__(self, num_bandits, bandit_type="bernoulli"):
    self.num_bandits = num_bandits
    self.bandit_rewards = np.zeros(num_bandits) # Numerator reward
    self.bandit_visits = np.zeros(num_bandits) # Denominator (total attempts)
    self.bandit_type = bandit_type
    self.bandit_parameters = np.zeros(num_bandits)
    self.bandit_name="Base_Bandit"

  def reset(self):
    self.bandit_rewards = np.zeros(self.num_bandits) # Numerator reward
    self.bandit_visits = np.zeros(self.num_bandits) # Denominator (total attempts)
    self.bandit_type = self.bandit_type
    self.bandit_parameters = np.zeros(self.num_bandits)

  def predict_bandit(self):
    raise NotImplementedError

  def update_parameters(self, bandit_id, reward):
    raise NotImplementedError
  

class ThompsonSampling(BanditMethod):

  def __init__(self,num_bandits, bandit_type = "bernoulli"):
    super().__init__(num_bandits, bandit_type)
    self.bandit_name="Thompson_Sampling"
    self.a = np.zeros(num_bandits)
    self.b = np.zeros(num_bandits)
    # Thompson sampling in a nutshell:
    # - Sample from the bandits, weighting by their parameters
    # Example: estimated bandits params: [0.1, 0.6, 0.4]
    # To sample from these, we normalize these into probabilities
    # - Sum of [0.1, 0.6, 0.4] = 1.1
    # - Probs = [0.1/1.1, 0.6/1.1, 0.4/1.1]
    # - Categorical distribution that we then sample from
    # - If we haven't looked at a specific bandit yet, we weight it highly
    # - e.g. if the bandit hasn't been visited, we upweight it with some weight

  def reset(self):
    self.bandit_rewards = np.zeros(self.num_bandits) # Numerator reward
    self.bandit_visits = np.zeros(self.num_bandits) # Denominator (total attempts)
    self.bandit_type = self.bandit_type
    self.bandit_parameters = np.zeros(self.num_bandits)
    self.a = np.ones(self.num_bandits)
    self.b = np.ones(self.num_bandits)

  def predict_bandit(self):

    # E.g. visits = [0,2,1] and params [0, 0.6, 0.4]
    # Parameters updated = [100, 0.6, 0.4]
    samples = np.random.beta(self.a, self.b)
    return int(np.argmax(samples))

  def update_parameters(self, bandit_id, reward):
      self.a[bandit_id] += reward
      self.b[bandit_id] += (1 - reward)

# mab_simulator.bandit_methods[0].bandit_parameters
# mab_simulator.bandit_methods[1].bandit_parameters
# mab_simulator.bandit_methods[2].bandit_parameters
# mab_simulator.bandit_methods[3].bandit_parameters

# ALL DONE
class EpsilonGreedy(BanditMethod):
    def __init__(self, num_bandits, epsilon=0.2, bandit_type = "bernoulli"):
      super().__init__(num_bandits, bandit_type)
      self.epsilon=epsilon
      self.bandit_name="Epsilon_Greedy"

    def predict_bandit(self):

      # Check to make sure all of the bandits have been visited
      not_visited = (self.bandit_visits == 0)
      if not_visited.any():
        not_visited_bandits = np.where(not_visited)[0]
        bandit_id = np.random.choice(not_visited_bandits)
        return bandit_id

      # If all bandits have been visited, then we proceed
      rand_num = np.random.rand()

      if rand_num < self.epsilon:
        return np.random.randint(self.num_bandits)
        # epsilon percent of the time, pick randomly

      else:
        return np.argmax(self.bandit_parameters)
        # The rest of the time, pick the best option

    def update_parameters(self, bandit_id, reward):
      self.bandit_visits[bandit_id] += 1 # Visited another time
      self.bandit_rewards[bandit_id] += reward

      # If the bandit has not been visited, default to parameter 0
      has_been_visited = self.bandit_visits > 0 # These may be zero sometimes
      self.bandit_parameters[has_been_visited] = (
          self.bandit_rewards[has_been_visited] / self.bandit_visits[has_been_visited])
      

class Random(BanditMethod):
    def __init__(self, num_bandits, bandit_type = "bernoulli"):
      super().__init__(num_bandits, bandit_type)
      self.bandit_name="Random"

    def predict_bandit(self):
      return np.random.randint(self.num_bandits)

    def update_parameters(self, bandit_id, reward):
      pass

class UCB(BanditMethod):
    def __init__(self,
        num_bandits, bandit_type = "bernoulli"):
      super().__init__(num_bandits, bandit_type)
      self.explore_cnt=0
      self.bandit_name="UCB"
      self.estimates = np.ones(self.num_bandits)

    def reset(self):
      self.bandit_rewards = np.zeros(self.num_bandits) # Numerator reward
      self.bandit_visits = np.zeros(self.num_bandits) # Denominator (total attempts)
      self.bandit_type = self.bandit_type
      self.bandit_parameters = np.zeros(self.num_bandits)
      self.estimates = np.ones(self.num_bandits)
      self.t = 0

    def predict_bandit(self):
      self.t += 1

      # Pick the best one with consideration of upper confidence bounds.
      ucb_values = self.estimates + np.sqrt(
          2 * np.log(self.t) / (1 + self.bandit_visits)
      )
      bandit_id = int(np.argmax(ucb_values))

      return bandit_id

    def update_parameters(self, bandit_id, reward):
      self.bandit_visits[bandit_id] += 1
      self.estimates[bandit_id] += (
          1. / (self.bandit_visits[bandit_id] + 1)
          * (reward - self.estimates[bandit_id])
      )

class FullExploit(BanditMethod):
    def __init__(self,
        num_bandits, bandit_type = "bernoulli"):
      super().__init__(num_bandits, bandit_type)
      self.explore_cnt=0
      self.bandit_name="FullExploit"

    def predict_bandit(self):
      # Check to make sure all of the bandits have been visited
      not_visited = (self.bandit_visits == 0)
      if not_visited.any():
        # print(np.where(not_visited))
        not_visited_bandits = np.where(not_visited)[0]

        bandit_id = np.random.choice(not_visited_bandits)
        return bandit_id

      else: # If not, choose the best bandit
        # TODO
        max_bandit = self.bandit_parameters.max()
        best_bandits = np.where(self.bandit_parameters == max_bandit)[0]
        return np.random.choice(best_bandits)

    def update_parameters(self, bandit_id, reward):
      self.bandit_visits[bandit_id] += 1 # Visited another time
      self.bandit_rewards[bandit_id] += reward

      # If the bandit has not been visited, default to parameter 0
      has_been_visited = self.bandit_visits > 0 # These may be zero sometimes
      self.bandit_parameters[has_been_visited] = (
          self.bandit_rewards[has_been_visited] / self.bandit_visits[has_been_visited])
      
# RANDOM - Saving probs stuff here
# # exp1
# num_bandits=5
# bandit_probs = np.array([0.55, 0.59, 0.61, 0.63, 0.58])

# # exp2
# num_bandits=10
# bandit_probs = np.array([0.45, 0.51, 0.54, 0.47, 0.51, 0.57, 0.64, 0.53, 0.61, 0.54])

# # exp3
# num_bandits=25
# bandit_probs = np.array([0.45, 0.42, 0.51, 0.50, 0.54, 0.66, 0.47, 0.51, 0.57,
#                          0.64, 0.53, 0.61, 0.54, 0.67, 0.44, 0.41, 0.58, 0.70,
#                          0.40, 0.65, 0.69, 0.55, 0.38, 0.43, 0.62])

# # exp4
# num_bandits=5
# bandit_probs = np.array([0.05, 0.70, 0.30, 0.40, 0.10])

# # exp5
# num_bandits=10
# bandit_probs = np.array([0.43, 0.10, 0.38, 0.17, 0.8, 0.22, 0.30, 0.14, 0.52, 0.20])

# # exp6
# num_bandits=25
# bandit_probs = np.array([0.02, 0.42, 0.39, 0.32, 0.14, 0.20, 0.13, 0.30, 0.08,
#                          0.80, 0.12, 0.10, 0.04, 0.38, 0.45, 0.18, 0.43, 0.29,
#                          0.51, 0.52, 0.05, 0.34, 0.03, 0.17, 0.22])



import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

sns.set(font_scale=1.175)


def build_methods(num_bandits):
  random_method = Random(num_bandits)
  full_exploit = FullExploit(num_bandits)
  eps_greedy = EpsilonGreedy(num_bandits, epsilon=0.2)
  t_sampling = ThompsonSampling(num_bandits)
  ucb = UCB(num_bandits)
  return [ucb, random_method, full_exploit, eps_greedy, t_sampling]


experiment_configs = {
    "exp1": np.array([0.55, 0.59, 0.61, 0.63, 0.58]),
    "exp2": np.array([0.45, 0.51, 0.54, 0.47, 0.51, 0.57, 0.64, 0.53, 0.61, 0.54]),
    "exp3": np.array([
        0.45, 0.42, 0.51, 0.50, 0.54, 0.66, 0.47, 0.51, 0.57,
        0.64, 0.53, 0.61, 0.54, 0.67, 0.44, 0.41, 0.58, 0.70,
        0.40, 0.65, 0.69, 0.55, 0.38, 0.43, 0.62,
    ]),
    "exp4": np.array([0.05, 0.70, 0.30, 0.40, 0.10]),
    "exp5": np.array([0.43, 0.10, 0.38, 0.17, 0.8, 0.22, 0.30, 0.14, 0.52, 0.20]),
    "exp6": np.array([
        0.02, 0.42, 0.39, 0.32, 0.14, 0.20, 0.13, 0.30, 0.08,
        0.80, 0.12, 0.10, 0.04, 0.38, 0.45, 0.18, 0.43, 0.29,
        0.51, 0.52, 0.05, 0.34, 0.03, 0.17, 0.22,
    ]),
}

trial_settings = [100, 1000, 10000]
all_results = []

for n_trials in trial_settings:
  for exp_name, bandit_probs in experiment_configs.items():
    num_bandits = len(bandit_probs)
    methods = build_methods(num_bandits)

    output_dir = f"./results/{exp_name}_n{n_trials}"
    mab_simulator = MABSimulator(
        bandit_probs,
        methods,
        num_trials=n_trials,
        output_path=output_dir,
    )
    mab_simulator.simulate()
    mab_simulator.save_log()

    df = mab_simulator.experiment_df

    ndf = df.sort_values(
      ["bandit_method", "simulation", "trial"],
      kind="mergesort",
    ).copy()
    ndf["cum_regret"] = ndf.groupby(
      ["bandit_method", "simulation"],
      sort=False,
    )["regret"].cumsum()

    plt.figure(figsize=(10, 6))
    sns.lineplot(x="trial", y="cum_regret", hue="bandit_method", data=ndf)
    plt.title(f"{exp_name} - cumulative regret (n={n_trials})")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/{exp_name}_plot_n{n_trials}.png")
    plt.close()

    final_regret = ndf.groupby(["bandit_method", "simulation"])["cum_regret"].max().reset_index()
    final_regret_summary = final_regret.groupby("bandit_method")["cum_regret"].mean().reset_index()
    final_regret_summary["experiment"] = exp_name
    final_regret_summary["num_trials"] = n_trials
    all_results.append(final_regret_summary)


summary_df = pd.concat(all_results, ignore_index=True)
os.makedirs("./results", exist_ok=True)
summary_df.to_csv("./results/summary_mean_final_cum_regret.csv", index=False)
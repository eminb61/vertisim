# from loop_input import *
# import itertools
# from tqdm.contrib.itertools import product
import numpy as np
import pandas as pd
from loop_input import *
import numpy as np
import time
from tqdm import tqdm
from itertools import product

def run_loops(passenger_arrival_process_, 
              aircraft_arrival_process_, 
              max_passenger_waiting_time_, 
              charging_time_, 
              layouts_, 
              only_aircraft_sim, 
              progress_bar,
              num_chargers,
              shared_charger_sets):
    output_path = f'vertisim single vertiport paper/pier_tl'

    all_combinations = list(product(passenger_arrival_process_, 
                                    aircraft_arrival_process_, 
                                    max_passenger_waiting_time_, 
                                    charging_time_, 
                                    layouts_, 
                                    only_aircraft_sim))

    for combination in all_combinations:
        (passenger_arrival_mu, 
         aircraft_arrival_mu, 
         waiting_time_threshold, 
         charge_time, 
         vertiport_layout, 
         sim_type) = combination

        loop_input(passenger_arrival_mu=passenger_arrival_mu, 
                   aircraft_arrival_mu=aircraft_arrival_mu,
                   passenger_interarrival_constant=None,  # passenger_interarrival_constant
                   aircraft_interarrival_constant=None,  # aircraft_interarrival_constant
                   charge_time_mu=charge_time,              
                   charge_time_constant=None,  # charge_time_constant                                   
                   waiting_time_threshold=waiting_time_threshold, 
                   vertiport_layout=vertiport_layout,
                   only_aircraft_sim=sim_type,
                   simultaneous_taxi_and_take_off=True,  # simultaneous_taxi_and_take_off
                   num_chargers=num_chargers,
                   shared_charger_sets=shared_charger_sets,
                   output_path=output_path)

        # Update progress bar
        progress_bar.update(1)

if __name__ == '__main__':
    passenger_arrival_process = [60]
    aircraft_arrival_process = list(3600 / (np.arange(4, 42, 2)))
    max_passenger_waiting_time = [600]
    charging_time = [720]
    # layouts = ['clover_2_fato_2_park_tl', 'clover_2_fato_4_park_tl', 'clover_2_fato_6_park_tl', 'clover_2_fato_8_park_tl',
    #            'clover_2_fato_10_park_tl', 'clover_2_fato_12_park_tl', 'clover_2_fato_14_park_tl']
    # layouts = ['linear_2_fato_2_park', 'linear_2_fato_4_park', 'linear_2_fato_6_park', 'linear_2_fato_8_park',
    #            'linear_2_fato_10_park', 'linear_2_fato_12_park', 'linear_2_fato_14_park'] 
    # layouts = ['clover_2_fato_2_park', 'clover_2_fato_4_park', 'clover_2_fato_6_park', 'clover_2_fato_8_park',
    #            'clover_2_fato_10_park', 'clover_2_fato_12_park', 'clover_2_fato_14_park']   
    layouts = ['pier_2_fato_2_park', 'pier_2_fato_4_park', 'pier_2_fato_6_park', 'pier_2_fato_8_park',
               'pier_2_fato_10_park', 'pier_2_fato_12_park', 'pier_2_fato_14_park']
    only_aircraft_sim = [True]

    shared_charger_sets = None #{
    #     1: ['PARK11'],
    #     2: ['PARK12'],
    #     3: ['PARK13'],
    #     4: ['PARK14'],
    #     5: ['PARK15', 'PARK16']
    # }
    num_chargers = 20 #len(shared_charger_sets)

    total_runs = 40
    total_combinations = len(passenger_arrival_process) * len(aircraft_arrival_process) * len(max_passenger_waiting_time) * len(charging_time) * len(layouts) * len(only_aircraft_sim)
    total_iterations = total_runs * total_combinations

    with tqdm(total=total_iterations, desc="Overall Progress") as progress_bar:
        for run in range(total_runs):
            run_loops(passenger_arrival_process, 
                      aircraft_arrival_process, 
                      max_passenger_waiting_time, 
                      charging_time, 
                      layouts, 
                      only_aircraft_sim, 
                      progress_bar,
                      num_chargers,
                      shared_charger_sets)

    print("All runs completed.")



# def run_vertisim():
#     # passenger_arrival_process = [150]
#     passenger_arrival_process = list(3600/(np.arange(10, 125, 5)))
#     passenger_interarrival_constant = [None]

#     aircraft_arrival_process = list(3600/(np.arange(4, 25, 1)))
#     aircraft_interarrival_constant = [None]

#     max_passenger_waiting_time = [600]
#     # charging_time_mu = [60*12]
#     charge_time_constant= [None]
#     # charging_time_mu = [60*16, 60*18, 60*20, 60*22, 60*24, 60*26, 60*28, 60*30] #60*1, 60*2, 60*4, 60*6, 60*8, 60*10, 60*12, 60*14, 60*16, 60*18, 60*20, 60*22, 60*24, 60*26, 60*28, 60*30
#     # charging_time_mu = [60*1, 60*2, 60*4, 60*6, 60*8, 60*10, 60*12, 60*14]
#     charging_time_mu = [60*1, 60*2, 60*4, 60*6, 60*8, 60*10, 60*12, 60*14, 60*16, 60*18, 60*20, 60*22, 60*24, 60*26, 60*28, 60*30]

#     # layouts = ['linear_2_fato_2_park', 'linear_2_fato_4_park', 'linear_2_fato_6_park', 'linear_2_fato_8_park',
#     #            'linear_2_fato_10_park', 'linear_2_fato_12_park', 'linear_2_fato_14_park']
#     # layouts = ['pier_2_fato_2_park', 'pier_2_fato_4_park', 'pier_2_fato_6_park', 'pier_2_fato_8_park',
#     #            'pier_2_fato_10_park', 'pier_2_fato_12_park', 'pier_2_fato_14_park']
#     # layouts = ['clover_2_fato_2_park', 'clover_2_fato_4_park', 'clover_2_fato_6_park', 'clover_2_fato_8_park',
#     #            'clover_2_fato_10_park', 'clover_2_fato_12_park', 'clover_2_fato_14_park', 'clover_2_fato_16_park']
#     # layouts = ['clover_2_fato_2_park_tl', 'clover_2_fato_4_park_tl', 'clover_2_fato_6_park_tl', 'clover_2_fato_8_park_tl',
#     #         'clover_2_fato_10_park_tl', 'clover_2_fato_12_park_tl', 'clover_2_fato_14_park_tl', 'clover_2_fato_16_park_tl']
#     # layouts = ['clover_1_fato_1_park', 'clover_1_fato_2_park', 'clover_1_fato_3_park', 'clover_1_fato_4_park',
#     #            'clover_1_fato_5_park', 'clover_1_fato_6_park', 'clover_1_fato_7_park', 'clover_1_fato_8_park', 
#     #            'clover_1_fato_9_park', 'clover_1_fato_10_park']
#     layouts = ['clover_1_fato_5_park']
#     simultaneous_taxi_and_take_off = True
#     # output_path = 'vertisim single vertiport paper/stochastic_only_aircraft'
#     output_path = f'vertisim single vertiport paper/section5'
#     only_aircraft_sim = [True]

#     for passenger_arrival_mu_, \
#         aircraft_arrival_mu_, \
#             passenger_interarrival_constant_, \
#                 aircraft_interarrival_constant_, \
#                     charge_time_mu_, \
#                         charge_time_constant_, \
#                             waiting_time_threshold_, \
#                                 vertiport_layout_, \
#                                     only_aircraft_sim_ in \
#             product(passenger_arrival_process, 
#                     aircraft_arrival_process, 
#                     passenger_interarrival_constant, 
#                     aircraft_interarrival_constant,
#                     charging_time_mu, 
#                     charge_time_constant, 
#                     max_passenger_waiting_time, 
#                     layouts, 
#                     only_aircraft_sim):

#         loop_input(passenger_arrival_mu_, 
#                    aircraft_arrival_mu_, 
#                    passenger_interarrival_constant_,
#                    aircraft_interarrival_constant_,
#                    charge_time_mu_, 
#                    charge_time_constant_,
#                    waiting_time_threshold_,
#                    vertiport_layout_,
#                    only_aircraft_sim_,
#                    simultaneous_taxi_and_take_off,
#                    output_path)


# if __name__ == '__main__':
#     start_time = time.time()
#     run_vertisim()
#     end_time = time.time()
#     time_taken = end_time - start_time
#     print(f'Total time to run experiments: {round(time_taken, 2)} seconds')




# Only aircraft simulation
# def run_vertisim():
#     passenger_arrival_process = [150]
#     passenger_interarrival_constant = [None]
#     aircraft_arrival_process = list(3600/(np.arange(4, 32, 2)))
#     aircraft_interarrival_constant = [None]
#     max_passenger_waiting_time = [False]
#     charging_time_mu = [60*12]
#     charge_time_constant= [None]

#     # layouts = ['linear_2_fato_2_park', 'linear_2_fato_4_park', 'linear_2_fato_6_park', 'linear_2_fato_8_park',
#     #            'linear_2_fato_10_park', 'linear_2_fato_12_park', 'linear_2_fato_14_park']
#     # layouts = ['pier_2_fato_2_park', 'pier_2_fato_4_park', 'pier_2_fato_6_park', 'pier_2_fato_8_park',
#     #            'pier_2_fato_10_park', 'pier_2_fato_12_park', 'pier_2_fato_14_park']
#     # layouts = ['clover_2_fato_2_park', 'clover_2_fato_4_park', 'clover_2_fato_6_park', 'clover_2_fato_8_park',
#     #            'clover_2_fato_10_park', 'clover_2_fato_12_park', 'clover_2_fato_14_park', 'clover_2_fato_16_park']
#     # layouts = ['clover_2_fato_2_park_tl', 'clover_2_fato_4_park_tl', 'clover_2_fato_6_park_tl', 'clover_2_fato_8_park_tl',
#     #         'clover_2_fato_10_park_tl', 'clover_2_fato_12_park_tl', 'clover_2_fato_14_park_tl', 'clover_2_fato_16_park_tl']
#     layouts = ['clover_1_fato_1_park', 'clover_1_fato_2_park', 'clover_1_fato_3_park', 'clover_1_fato_4_park',
#                'clover_1_fato_5_park', 'clover_1_fato_6_park', 'clover_1_fato_7_park', 'clover_1_fato_8_park', 
#                'clover_1_fato_9_park', 'clover_1_fato_10_park']
#     # layouts = ['clover_1_fato_10_park']
#     simultaneous_taxi_and_take_off = True
#     output_path = 'vertisim single vertiport paper/stochastic_only_aircraft'
#     only_aircraft_sim = [True]

#     for passenger_arrival_mu_, \
#         aircraft_arrival_mu_, \
#             passenger_interarrival_constant_, \
#                 aircraft_interarrival_constant_, \
#                     charge_time_mu_, \
#                         charge_time_constant_, \
#                             waiting_time_threshold_, \
#                                 vertiport_layout_, \
#                                     only_aircraft_sim_ in \
#             product(passenger_arrival_process, 
#                     aircraft_arrival_process, 
#                     passenger_interarrival_constant, 
#                     aircraft_interarrival_constant,
#                     charging_time_mu, 
#                     charge_time_constant, 
#                     max_passenger_waiting_time, 
#                     layouts, 
#                     only_aircraft_sim):

#         loop_input(passenger_arrival_mu_, 
#                    aircraft_arrival_mu_, 
#                    passenger_interarrival_constant_,
#                    aircraft_interarrival_constant_,
#                    charge_time_mu_, 
#                    charge_time_constant_,
#                    waiting_time_threshold_,
#                    vertiport_layout_,
#                    only_aircraft_sim_,
#                    simultaneous_taxi_and_take_off,
#                    output_path)


# if __name__ == '__main__':
#     start_time = time.time()
#     run_vertisim()
#     end_time = time.time()
#     time_taken = end_time - start_time
#     print(f'Total time to run experiments: {round(time_taken, 2)} seconds')


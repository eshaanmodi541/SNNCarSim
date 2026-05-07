import math
import random

import snntorch as snn
import torch

import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Things to implement:
#     1. World/enviorment
#         rectangular arena with obstacles and walls
#         randomize obstacles between trials to generalize network
#     2. Robot state
#         x position/ y position/ heading
#         updating is simple trignometry (differential drive kinematics)
#     3. Ultrasonic raycast
#         cast ray forward from heading and position
#         feed into SNN
#     4. SNN wrapper (using snnTorch)
#     5. training Loop
#     6. reward function 
#         positive reward for every timestep the robot is alive and moves forward
#         negetive reward for hitting a wall
#     7. matplotlib visualisation

# OOP

# Simulation
# ├── World
# │   ├── Obstacle (×N)
# │   └── walls (4× Obstacle)
# ├── Robot
# └── SNNController

class Simulation:
    
    def __init__(self, numSims, timesteps):
        self.num_episodes = numSims #idk what this should be tbh
        self.timesteps = timesteps

    def run_episode(self):
        self.world.reset()
        self.world.build_walls()
        self.world.randomize_obstacles(5)

        self.robot.x = self.world.x/2
        self.robot.y = self.world.y/2
        self.robot.heading = random.random(0, 2*math.pi)
        self.robot.updateWheelSpeed(0, 0)
        
        total_reward = 0
        spike_history = []

        # we have to simulate a certain timesteps where we pass stuff into the SNN
        for step in range(self.timesteps):

            new_raycast = self.world.raycast_distance(self.robot.x, self.robot.y, self.robot.heading)
            
            LMSpeed, RMSpeed, spikes = self.snn.snn_pass(new_raycast)
            spike_history.append(spikes)

            prev_x = self.robot.x
            prev_y = self.robot.y
            self.robot.updateWheelSpeed(LMSpeed, RMSpeed)
            self.robot.updatePos()

            forward_progress = math.dist((self.robot.x, self.robot.y),(prev_x, prev_y))
            total_reward += forward_progress

            if self.world.check_collision(self.robot.x, self.robot.y):
                total_reward -= 100
                break

        return total_reward, spike_history

    def train(self):
        self.snn.load_weights()

        self.world = World(600, 600)
        self.robot = Robot(self.world.x/2, self.world.y/2, random.random(0, 2*math.pi))
        self.snn = SNNController()

        for episode in range(self.num_episodes):

            reward, spike_history = self.run_episode()

            self.snn.updateWeightsBPTT(reward, spike_history)

            if episode % 10 == 0:
                print(episode, reward)
                self.snn.save_weights

    def visualize(self, world, robot):
        #AI CODE:
        plt.clf()
        fig, ax = plt.gcf(), plt.gca()
        
        ax.set_xlim(0, world.x)
        ax.set_ylim(0, world.y)
        ax.set_aspect('equal')
        ax.set_facecolor('#1a1a2e')
        
        for obs in world.obstacles:
            rect = patches.Rectangle(
                (obs.x, obs.y), obs.width, obs.height,
                linewidth=1, edgecolor='cyan', facecolor='#16213e'
            )
            ax.add_patch(rect)

        size = 10
        tip_x = robot.x + math.cos(robot.heading) * size
        tip_y = robot.y + math.sin(robot.heading) * size
        left_x = robot.x + math.cos(robot.heading + 2.5) * size * 0.5
        left_y = robot.y + math.sin(robot.heading + 2.5) * size * 0.5
        right_x = robot.x + math.cos(robot.heading - 2.5) * size * 0.5
        right_y = robot.y + math.sin(robot.heading - 2.5) * size * 0.5
        
        triangle = plt.Polygon(
            [[tip_x, tip_y], [left_x, left_y], [right_x, right_y]],
            color='yellow'
        )
        ax.add_patch(triangle)
        
        ray_dist = world.raycast_distance(robot.x, robot.y, robot.heading)
        ray_end_x = robot.x + math.cos(robot.heading) * ray_dist
        ray_end_y = robot.y + math.sin(robot.heading) * ray_dist
        ax.plot([robot.x, ray_end_x], [robot.y, ray_end_y], 
                color='red', linewidth=1, alpha=0.7)
        
        plt.pause(0.01)

class World:
    
    def __init__(self, x, y):
        self.obstacles = []
        self.x = x
        self.y = y

    def reset(self):
        self.obstacles = []

    def randomize_obstacles(self, obs):
        self.num_obstacles = obs
        attempts = 0
        
        while len(self.obstacles) < self.num_obstacles and attempts < 100:
            attempts += 1
            
            w = random.randint(30, 80)
            h = random.randint(30, 80)
            x = random.randint(1, self.x  - w - 1)
            y = random.randint(1, self.y - h - 1)
            
            new_obs = Obstacle(x, y, w, h)
            
            cx = self.x  / 2
            cy = self.y / 2
            if abs(x - cx) < 100 and abs(y - cy) < 100:
                continue
            
            self.obstacles.append(new_obs)

    def build_walls(self):
        self.obstacles.append(Obstacle(1, 0, self.x - 2, 1))
        self.obstacles.append(Obstacle(self.x - 1, 1, 1, self.y - 2))
        self.obstacles.append(Obstacle(1, self.y - 1, self.x - 2, 1))
        self.obstacles.append(Obstacle(0, 1, 1, self.y - 2))

    def raycast_distance(self, originX, originY, angle):
        min_raycast = math.inf
        for obstacle in self.obstacles:
            raycast = obstacle.intersectsRay(originX, originY, angle)
            if raycast != None:
                min_raycast = min(raycast, min_raycast)

        return min_raycast

    def check_collision(self, originX, originY):
        # TODO: check if the robot is inside the walss rather than just the origin point
        # maybe try reusing the SLAM code or smth (might be overkill)
        for obstacle in self.obstacles:
            if obstacle.x < originX and (obstacle.x + obstacle.width) > originX:
                if obstacle.y < originY and (obstacle.y + obstacle.height) > originY:
                    return True
            
        return False

class Obstacle:
    
    def __init__(self, x, y, width, height):
        self.x = x
        self.y = y
        self.width = width
        self.height = height

    def intersectsRay(self, originX, originY, angle):
        dir_x = math.cos(angle)
        dir_y = math.sin(angle)

        box_left   = self.x
        box_right  = self.x + self.width
        box_bottom = self.y
        box_top    = self.y + self.height

        if dir_x != 0:
            tx_entry = (box_left - originX) / dir_x
            tx_exit = (box_right - originX) / dir_x
        else: 
            tx_entry = -1 * (math.inf)
            tx_exit = (math.inf)

        if tx_entry > tx_exit:
            temp = tx_exit
            tx_exit = tx_entry
            tx_entry = temp

        if dir_y != 0:
            ty_entry = (box_bottom - originY) / dir_y
            ty_exit = (box_top - originY) / dir_y
        else: 
            ty_entry = -1 * (math.inf)
            ty_exit = (math.inf)

        if ty_entry > ty_exit:
            temp = ty_exit
            ty_exit = ty_entry
            ty_entry = temp

        t_entry = max(tx_entry, ty_entry) 
        t_exit  = min(tx_exit,  ty_exit) 
        
        if t_entry > t_exit: return None
        if t_exit  < 0: return None
        
        if t_entry < 0: return t_exit
        
        return t_entry

class Robot:
    # TODO: we can still optionally store the previous positions to visualise
    
    def __init__(self, x, y, h):
        self.x = x
        self.y = y
        self.heading = h
        self.RWSpeed = 0
        self.LWSpeed = 0
        self.linVel = 0
        self.angvel = 0
        self.trackWidth = 0 #fill in with real value later

    def updateWheelSpeed(self, wheelOneSpeed, wheelTwoSpeed):
        self.RWSpeed = wheelOneSpeed
        self.LWSpeed = wheelTwoSpeed

    def updatePos(self):
        self.linVel = (self.RWSpeed + self.LWSpeed) / 2
        self.angVel = (self.RWSpeed - self.LWSpeed) / self.trackWidth

        self.heading = self.heading + self.angVel
        self.x += math.cos(self.heading) * self.linVel
        self.y += math.sin(self.heading) * self.linVel

class SNNController:
    
    def __init__(self):
        pass

    def snn_pass(self, distance):
        # to convert the distance we need to first squish it between 0 and 1
        # then we use spikegen.rate(data, num_steps=num_steps). i think 10 is a good number but idk
        # research wether we should use rate or latency coding for a solid value

        # # layer parameters
        # num_inputs = 784
        # num_hidden = 1000
        # num_outputs = 10
        # beta = 0.99

        # # initialize layers
        # fc1 = nn.Linear(num_inputs, num_hidden)
        # lif1 = snn.Leaky(beta=beta)
        # fc2 = nn.Linear(num_hidden, num_outputs)
        # lif2 = snn.Leaky(beta=beta)

        # # Initialize hidden states
        # mem1 = lif1.init_leaky()
        # mem2 = lif2.init_leaky()

        # # record outputs
        # mem2_rec = []
        # spk1_rec = []
        # spk2_rec = []


    def load_weights(self):
        pass

    def save_weights(self):
        pass

    def updateWeightsBPTT(self):
        pass

    def updateWeightsSTDP(self):
        pass
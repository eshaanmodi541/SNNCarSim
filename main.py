import math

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
    
    def __init__(self):
        pass

    def run_episode(self):
        pass

    def train(self):
        pass

    def visualize(self):
        pass

class World:
    
    def __init__(self):
        pass

    def reset(self):
        pass

    def randomize_obstacles(self):
        pass

    def raycast_distance(self):
        pass

    def check_collision(self):
        pass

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

    def snn_pass(self):
        pass

    def load_weights(self):
        pass

    def save_weights(self):
        pass
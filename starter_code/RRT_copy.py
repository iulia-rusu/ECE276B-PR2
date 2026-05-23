import numpy as np
import time

# np.random.seed(42) #for reproducible random sampling of nodes

def sample_Free(boundary, goal, goal_samplep = 0.8):
    """
    Sample generator
    Uses boundary: [['xmin', 'ymin', 'zmin', 'xmax', 'ymax', 'zmax','r','g','b']]
    to sample randomly somewhere in valid space 
    some percent of time, we forcibly sample the goal"""
    [[xmin,  ymin, zmin, xmax, ymax, zmax, _, _, _]] = boundary 
    [gx, gy, gz] = goal
    # print(f"goal: {[gx, gy, gz]}")
    rands = np.random.random() #samples a random value 0 - 1, if > goal_samp it will sample goal
    if rands >= goal_samplep: # some percent of time, sample the goal
        x = [gx, gy, gz]
        
    else:
        x_d = np.random.uniform(xmin, xmax)
        y_d = np.random.uniform(ymin, ymax)
        z_d = np.random.uniform(zmin, zmax)
        x = [x_d, y_d, z_d]

    return np.array(x)   

# def Nearest(x_rand, V):
#     """
#     V is a list of all currently acceptable nodes in the graph
#     Checks euclidean distance 
#     """
#     dists = []
#     for node in V: #node is an array of x,y,z
#         dist = np.linalg.norm(node - x_rand)
#         dists.append(dist)
#     smallestVidx = np.argmin(dists) #index in V with the smallest distance (parent)
#     x_nearest = V[smallestVidx] # value of the parent 
#     return smallestVidx, x_nearest

def Nearest(x_rand, V):
    """
    V is a list of all currently acceptable nodes in the graph
    Checks euclidean distance 
    """
    V_arr = np.array(V) # vectorized this for speedup
    dists = np.linalg.norm(V_arr - x_rand, axis=1)
    smallestVidx = np.argmin(dists)
    x_nearest = V[smallestVidx]
    return smallestVidx, x_nearest



def Steer_e(x_rand, x_nearest, epsilon= 0.5, steer_type = 'line'):
    """Moves in the direction FROM x_nearest TO x_rand for a distance of epsilon
    steer_type: controls connection type, for now set default to line
    Returns: x_new
    """
    if steer_type == 'line':
        diff_vect = x_rand - x_nearest
        magnitude = np.linalg.norm(diff_vect)
        if magnitude <= epsilon:
            # return the x_rand value as x_new
            # edge cost should be updated 
            x_new = x_rand
            # edge_cost = magnitude 
        else:
            unit_vect = diff_vect/magnitude
            x_new = unit_vect * epsilon + x_nearest
            # edge_cost = epsilon
    return x_new #, edge_cost 

def collision_checker(x_new, x_nearest, blocks):
    """Used for RRT algorithm, should check the straight line connecting. Using slab method
    x_new and x_nearest for collision with boundary and blocks of an env.
    Inputs:
    x_nearest: node of existing graph
    x_new: proposed new node
    boundary: single array of: [['xmin', 'ymin', 'zmin', 'xmax', 'ymax', 'zmax','r','g','b']]
    blocks: can be multiple arrays of: ['xmin', 'ymin', 'zmin', 'xmax', 'ymax', 'zmax','r','g','b']
    
    Returns: Boolean for collision
    True is collision
    False is no collision"""
    # TODO: edit this so it can be used in runtest on line 189 as a stand alone to check if the whole generated path 
   
    slope_vec = 1/(x_new- x_nearest) # inverse slope of my line segment
    # print(slope_vec)    
    for block in blocks:
        # print(block)
        [xmin, ymin, zmin, xmax, ymax, zmax, _, _, _] = block
        #check if segment runs parallel to slab
        if x_new[0] - x_nearest[0] == 0:
            if xmin <= x_nearest[0] <= xmax:
                t_near_x = -np.inf
                t_far_x = np.inf
            else:
                continue
        else:
            t_near_x = (xmin - x_nearest[0]) * slope_vec[0]
            t_far_x = (xmax - x_nearest[0]) * slope_vec[0]
        
        if x_new[1] - x_nearest[1] == 0:
            if ymin <= x_nearest[1] <= ymax:
                t_near_y = -np.inf
                t_far_y = np.inf
            else:
                continue
        else:
            t_near_y = (ymin - x_nearest[1]) * slope_vec[1]
            t_far_y = (ymax - x_nearest[1]) * slope_vec[1]

        if x_new[2] - x_nearest[2] == 0:
            if zmin <= x_nearest[2] <= zmax:
                t_near_z = -np.inf
                t_far_z = np.inf
            else:
                continue
        else:
            t_near_z = (zmin - x_nearest[2]) * slope_vec[2]
            t_far_z = (zmax - x_nearest[2]) * slope_vec[2]

   
            
        t_near_x, t_far_x = min(t_near_x, t_far_x), max(t_near_x, t_far_x)
    
        t_near_y, t_far_y = min(t_near_y, t_far_y), max(t_near_y, t_far_y)
        
        t_near_z, t_far_z = min(t_near_z, t_far_z), max(t_near_z, t_far_z)

        t_near = max(t_near_x, t_near_y, t_near_z)
        t_far = min(t_far_x, t_far_y, t_far_z)

        if t_near <= t_far and t_far >= 0 and t_near <= 1:
            return True
        
    return False 



class RRT:
    __slots__ = ['boundary', 'blocks']
    def __init__(self, boundary, blocks):
        self.boundary = boundary
        self.blocks = blocks


    def RRT_base(self,start, goal, epsilon = 0.3, goal_samplep = 0.9, n = 200000, max_time = 300):
        """Base RRT model for simple E1-E5 mazes
        uses examples:
        start = np.array([0.0, 0.0, 1.0])
        goal = np.array([12.0, 12.0, 5.0])

        """

        #TODO: in the future see if you can toggle epsilon ( different growth of tree), sample function to be non-random,

        xs = start
        V = [xs] #all working nodes
        E = [] #edges, all the same except the last one can be less than epsilon
        parent_nodes = []
        t_start = time.time()
        for i in range(n):
            if time.time() - t_start > max_time:
                print(f"time limit of {max_time}s reached after {i} iterations")
                break
            x_rand = sample_Free(self.boundary, goal, goal_samplep)
            smallestVidx, x_nearest = Nearest(x_rand, V)
            x_new = Steer_e(x_rand, x_nearest, epsilon, steer_type = 'line') #maybe add edge cost
            if collision_checker(x_new, x_nearest, self.blocks) == False: # False means no collision
                V.append(x_new)
                # E.append(edge_cost)
                parent_nodes.append(smallestVidx) 
                if np.sum((x_new - goal)**2) <= 0.1: #tol is the same as in main.py
                    print(f"terminated in {i} iterations")
                    break #breaks this loop
        else:
            print("ran out of iterations")

        #path reconstruction
        rverse_path = []
        idx = len(V) - 1  
        while idx != 0:
            rverse_path.append(V[idx]) #add the value of that node
            idx = parent_nodes[idx - 1] # new idx of node is the parent and -1 bc parent_nodes is shorter than V by 1
        rverse_path.append(V[0])  # add the start

        #flip to get chronological path    
        path = rverse_path[: : -1]

        print('length of V:', len(V))
        return np.array(path), np.array(V)
    
    # for more complicated faster code try alternatives to RRT, like RRT*, RRT connect
    def RRT_Connect(self, start, goal, epsilon = 0.3, goal_samplep = 0.9, n = 10000, V= None):
        """RRT-Connect Model for mazes E6-7, desinged to run with V_a and V_b
            trees. Trees grow till At the end of the run
            Va at start, Vb at goal. 
            Additional V=None
        """
        #TODO: in the future see if you can toggle epsilon ( different growth of tree), sample function to be non-random,
        
        xs = start
        V_a = [xs] #all working nodes
        V_b = [goal]
        E = [] #edges, all the same except the last one can be less than epsilon
        parent_nodes_a = []
        parent_nodes_b = []
        for i in range(n):
            x_rand = sample_Free(self.boundary, goal, goal_samplep)
            smallestVidx_a, x_nearest = Nearest(x_rand, V_a)
            #steers FROM x_nearest TO x_rand
            x_new = Steer_e(x_rand, x_nearest, epsilon, steer_type = 'line') 
            if not np.array_equal(x_new, x_nearest):
                #if collision free add to V_a
                if collision_checker(x_new, x_nearest, self.blocks) == False: # False means no collision
                    V_a.append(x_new)
                    parent_nodes_a.append(smallestVidx_a) # this is basically like adding the edge
                    #now switch trees, use x_new to find nearest node in V_b
                    smallestVidx_b, x_nearest_prime = Nearest(x_new, V_b)
                    # steer FROM x_nearest_prime TO x_new
                    x_new_prime = Steer_e(x_new, x_nearest_prime, epsilon, steer_type = 'line') 
                    # check if collision free
                    if collision_checker(x_new_prime, x_nearest_prime, self.blocks) == False:
                        V_b.append(x_new_prime)
                        parent_nodes_b.append(smallestVidx_b)
                        #compare distance between prime now! used to be goal
                        if np.sum((x_new - x_new_prime)**2) <= 0.1: #tol is the same as in main.py
                            #check collision AGAIN just incase x_new and x_new_prime have some obstacle
                            if collision_checker(x_new, x_new_prime, self.blocks) == False:
                                print(f"terminated in {i} iterations")
                                break #breaks this loop 
            #compare V_a and V_b
            if len(V_b) < len(V_a):
                #swap the two trees
                V_a, V_b = V_b, V_a
                parent_nodes_a, parent_nodes_b = parent_nodes_b, parent_nodes_a

        else:      
            print("ran out of iterations")

        # check which V has the starting position in it
        if not np.array_equal(V_a[0], start):
            V_a, V_b = V_b, V_a
            parent_nodes_a, parent_nodes_b = parent_nodes_b, parent_nodes_a

        #path reconsutruction
        #do V_a and V_b seperately both from the x_new/x_new_prime (meeting location)
        #V_a goes from x_new to front and has to be flipped
        rverse_path = []
        idx = len(V_a) - 1  
        while idx != 0:
            rverse_path.append(V_a[idx]) #add the value of that node
            idx = parent_nodes_a[idx - 1] # new idx of node is the parent and -1 bc parent_nodes is shorter than V by 1
        rverse_path.append(V_a[0])  # add the start, because while loops excludes idx = 0
        #flip to get chronological path    
        path_a = rverse_path[: : -1]
        
        #V_b goes from x_new_prime to goal
        path_b = []
        idx = len(V_b) -1
        while idx != 0: # go from last item in V_b to first ( goal )
            path_b.append(V_b[idx])
            idx = parent_nodes_b[idx - 1]
        path_b.append(goal) 

        path = np.array(path_a + path_b)

        # return which ever V list has the starting position in it, as V_a
        # print('length of V:', len(V))
        return np.array(path), np.array(V_a)
            
            
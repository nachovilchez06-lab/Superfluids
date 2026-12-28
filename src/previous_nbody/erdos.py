import numpy as np
import matplotlib.pyplot as plt
import os


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT_DIR, "data", "simulation_outputs", "previous_nbody")
data = np.load(os.path.join(DATA_DIR, "redcompleja.npz"))

sigma = data["sigma"]
Rf = data["Rf"]









plt.figure(figsize = (8,8))
plt.plot(sigma,Rf,alpha=0.9,label='rk4')

plt.xlabel('sigma')
plt.ylabel('R')
plt.title('Kuramoto')
plt.tight_layout()
plt.grid(True,ls=':')
plt.show()

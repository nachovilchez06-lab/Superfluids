import numpy as np
import matplotlib.pyplot as plt


with open("redcompleja.txt","r",encoding="utf-8") as f:
    exec(f.read(),globals())









plt.figure(figsize = (8,8))
plt.plot(sigma,Rf,alpha=0.9,label='rk4')

plt.xlabel('sigma')
plt.ylabel('R')
plt.title('Kuramoto')
plt.tight_layout()
plt.grid(True,ls=':')
plt.show()

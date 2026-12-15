import matplotlib.pyplot as plt

with open("trasformada.txt","r",encoding="utf-8") as f:
    exec(f.read(),globals())

plt.figure(figsize=(8, 8))
plt.subplot(2, 2, 1)
plt.plot(x,p_fourier, label='Fourier')
plt.xlabel("x")
plt.ylabel("Fourier p")
plt.grid(True)
plt.subplot(2, 2, 2)
plt.plot(x,t_fourier, label='Fourier')
plt.xlabel("x")
plt.ylabel("Fourier t")
plt.grid(True)
plt.subplot(2, 2, 3)
plt.plot(x,e_fourier,label='Fourier')
plt.xlabel("x")
plt.ylabel("Fourier e")
plt.grid(True)
plt.tight_layout()
plt.show()
import random
import matplotlib.pyplot as plt
import numpy as np

def fracture_simulation(rows=10, cols=10):
    total_cells = rows * cols
    timestep = 1
    network = np.round(np.random.uniform(0, 4, (rows, cols)), 2)
    finished = np.zeros((rows, cols), dtype=int)

    # Initialize the plot
    fig, ax = plt.subplots()
    plt.ion()  # Turn on interactive mode for live updates

    while 0 in finished:
        ax.clear()
        ax.set_title(f'Fracture Simulation - Timestep {timestep}')
        ax.imshow(network, cmap='viridis', vmin=0, vmax=4)
        plt.colorbar(ax.imshow(network, cmap='viridis', vmin=0, vmax=4), ax=ax)
        plt.pause(0.5)  # Pause to show the grid

        timestep += 1

        # Increment values and mark finished cells
        for i in range(rows):
            for j in range(cols):
                if finished[i][j] == 0:
                    network[i][j] += 0.1
                    if network[i][j] >= 4:
                        finished[i][j] = 1

    plt.ioff()  # Turn off interactive mode
    plt.show()  # Final display

fracture_simulation()

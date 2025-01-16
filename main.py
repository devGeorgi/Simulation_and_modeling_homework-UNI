import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

def fracture_simulation(rows=10, cols=10, breaking_point=1, delay=0.5, forceadd = 0.01 ):
    timestep = 1
    network = np.round(np.random.uniform(0, breaking_point * 0.39, (rows, cols)), 2) 
    finished = np.zeros((rows, cols), dtype=int)
    ai = np.random.randint(rows)
    aj = np.random.randint(cols)
    ab = np.round(np.random.uniform(breaking_point * 9, breaking_point * 11), 2)

    # Dynamically adjust the color map based on breaking_point
    colors = [
        (0, 0, 1),  # Blue for low values
        (1, 0, 0),  # Red at breaking_point
        (0.5, 0, 0),  # Dark red just above breaking_point
        (0, 0, 0)   # Black for anomalies beyond the anomaly threshold
    ]
    nodes = [0.0, breaking_point / ab, 0.9, 1.0] 
    custom_cmap = LinearSegmentedColormap.from_list("enhanced_cmap", list(zip(nodes, colors)))

    # Initialize the plot
    plt.ion()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

    im = ax2.imshow(network, cmap=custom_cmap, vmin=0, vmax=ab)
    cbar = fig.colorbar(im, ax=ax2, orientation='vertical', fraction=0.046, pad=0.04)
    ax2.set_title('Energy Levels Visualization')

    try:
        while True:
            if not plt.fignum_exists(fig.number):
                break

            # Numerical grid (left)
            ax1.clear()
            ax1.set_title(f'Fracture Simulation - Timestep {timestep}\n'
                          f'Anomaly at ({ai}, {aj}) with threshold {ab:.2f}')
            ax1.set_xlim(-0.5, cols - 0.5)
            ax1.set_ylim(rows - 0.5, -0.5)
            ax1.set_xticks(range(cols))
            ax1.set_yticks(range(rows))
            ax1.grid(True)

            for i in range(rows):
                for j in range(cols):
                    color = 'red' if (i == ai and j == aj) else 'black'
                    weight = 'bold' if (i == ai and j == aj) else 'normal'
                    ax1.text(j, i, f'{network[i, j]:.2f}', ha='center', va='center', 
                             fontsize=8, color=color, fontweight=weight)

            # Update the color grid (right)
            im.set_data(network)
            cbar.update_normal(im)

            plt.pause(delay)
            timestep += 1

            # Increment values and spread energy
            for i in range(rows):
                for j in range(cols):
                    if finished[i][j] > -1:
                        network[i][j] += forceadd
                        if network[i][j] >= breaking_point:
                            if network[i][j] >= breaking_point:
                                # if the cell at row i and col j the cell where the anomaly is and
                                # the anomaly value is less than the breaking point
                                # then move on
                                if i == ai and j == aj and not network[i][j] >= ab:
                                    continue
                                finished[i][j] = 1
                                energy_to_distribute = network[i][j] / 4  # Store the energy to distribute
                                if i > 0:
                                    network[i-1][j] += energy_to_distribute
                                if i < rows - 1:
                                    network[i+1][j] += energy_to_distribute
                                if j > 0:
                                    network[i][j-1] += energy_to_distribute
                                if j < cols - 1:
                                    network[i][j+1] += energy_to_distribute
                                network[i][j] = 0  # Reset the cell after distributing energy


    except KeyboardInterrupt:
        print("Simulation terminated by user.")

    plt.ioff()
    plt.show()

fracture_simulation()

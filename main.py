import matplotlib.pyplot as plt
import numpy as np
import time
from matplotlib.colors import LinearSegmentedColormap

def fracture_simulation(rows=10, cols=10, breaking_point=1, delay=0, forceadd=0.01):
    timestep = 1
    network = np.round(np.random.uniform(0, breaking_point, (rows, cols)), 2)
    finished = np.zeros((rows, cols), dtype=int)
    total_cells = rows * cols
    broken_frequency = {}  # Dictionary to track frequency of broken cell counts
    cumulative_broken_cells = 0
    energy_redistributed_per_timestep = []

    # Set anomaly to always be in the center and make it a 2x2 square
    center_row, center_col = rows // 2 - 1, cols // 2 - 1
    anomaly_coords = [(center_row, center_col), (center_row, center_col + 1),
                      (center_row + 1, center_col), (center_row + 1, center_col + 1)]
    anomaly_breaking_points = {
        (center_row, center_col): np.round(np.random.uniform(breaking_point * 9, breaking_point * 11), 2),
        (center_row, center_col + 1): np.round(np.random.uniform(breaking_point * 9, breaking_point * 11), 2),
        (center_row + 1, center_col): np.round(np.random.uniform(breaking_point * 9, breaking_point * 11), 2),
        (center_row + 1, center_col + 1): np.round(np.random.uniform(breaking_point * 9, breaking_point * 11), 2)
    }

    # Dynamically adjust the color map based on breaking_point
    colors = [
        (0, 0, 1),  # Blue for values 0-1
        (1, 0, 0),  # Red for values at breaking_point (1)
        (0.5, 0, 0),  # Dark red for values just above breaking_point
        (0, 0, 0)   # Black for anomalies beyond their thresholds
    ]
    nodes = [0.0, breaking_point / max(anomaly_breaking_points.values()), 0.9, 1.0]
    custom_cmap = LinearSegmentedColormap.from_list("enhanced_cmap", list(zip(nodes, colors)))

    # Initialize the plot
    plt.ion()
    fig = plt.figure(figsize=(12, 10))
    grid = plt.GridSpec(3, 2, height_ratios=[1, 1, 0.5])

    ax1 = fig.add_subplot(grid[0, 0])
    ax2 = fig.add_subplot(grid[0, 1])
    ax3 = fig.add_subplot(grid[2, :])

    im = ax2.imshow(network, cmap=custom_cmap, vmin=0, vmax=max(anomaly_breaking_points.values()))
    cbar = fig.colorbar(im, ax=ax2, orientation='vertical', fraction=0.046, pad=0.04)
    ax2.set_title('Energy Levels Visualization')

    try:
        while True:
            if not plt.fignum_exists(fig.number):
                break

            # Numerical grid (left)
            ax1.clear()
            ax1.set_title(f'Fracture Simulation - Timestep {timestep}\n'
                          f'Anomaly Breaking Points: [Top Left: {anomaly_breaking_points[(center_row, center_col)]:.2f}, '
                          f'Top Right: {anomaly_breaking_points[(center_row, center_col + 1)]:.2f}, '
                          f'Bottom Left: {anomaly_breaking_points[(center_row + 1, center_col)]:.2f}, '
                          f'Bottom Right: {anomaly_breaking_points[(center_row + 1, center_col + 1)]:.2f}]')
            ax1.set_xlim(-0.5, cols - 0.5)
            ax1.set_ylim(rows - 0.5, -0.5)
            ax1.set_xticks(range(cols))
            ax1.set_yticks(range(rows))
            ax1.grid(True)

            for i in range(rows):
                for j in range(cols):
                    color = 'red' if (i, j) in anomaly_coords else 'black'
                    weight = 'bold' if (i, j) in anomaly_coords else 'normal'
                    ax1.text(j, i, f'{network[i, j]:.2f}', ha='center', va='center', 
                             fontsize=8, color=color, fontweight=weight)

            # Count and update broken cells
            broken_this_step = 0
            energy_redistributed = 0
            for i in range(rows):
                for j in range(cols):
                    if finished[i][j] > -1:
                        network[i][j] += forceadd
                        breaking_threshold = anomaly_breaking_points.get((i, j), breaking_point)
                        if network[i][j] >= breaking_threshold:
                            finished[i][j] = 1
                            broken_this_step += 1

                            energy_to_distribute = network[i][j] / 4
                            energy_redistributed += network[i][j]
                            if i > 0:
                                network[i-1][j] += energy_to_distribute
                            if i < rows - 1:
                                network[i+1][j] += energy_to_distribute
                            if j > 0:
                                network[i][j-1] += energy_to_distribute
                            if j < cols - 1:
                                network[i][j+1] += energy_to_distribute
                            network[i][j] = 0  # Reset the cell after distributing energy

            # Update results tracking
            if broken_this_step > 0:
                if broken_this_step not in broken_frequency:
                    broken_frequency[broken_this_step] = 0
                broken_frequency[broken_this_step] += 1
            cumulative_broken_cells += broken_this_step
            energy_redistributed_per_timestep.append(energy_redistributed)

            # Update the frequency plot (bottom)
            ax3.clear()
            ax3.bar(broken_frequency.keys(), broken_frequency.values(), color='blue', edgecolor='black')
            ax3.set_title('Frequency of Broken Cells')
            ax3.set_xlabel('Number of Cells Broken')
            ax3.set_ylabel('Frequency')
            ax3.set_xlim(0, total_cells)  # Set x-axis from 0 to total_cells

            # Adjust y-axis dynamically with a minimum range
            current_max_frequency = max(broken_frequency.values()) if broken_frequency else 0
            ax3.set_ylim(0, max(10, current_max_frequency + 2))

            # Update the color grid (right)
            im.set_data(network)
            cbar.update_normal(im)

            if delay > 0:
                plt.pause(delay)
            else:
                fig.canvas.draw()
                fig.canvas.flush_events()

            timestep += 1

    except KeyboardInterrupt:
        print("Simulation terminated by user.")

    plt.ioff()
    plt.show()

    # Open results in a new window
    plt.figure(figsize=(12, 6))

    # 1. Cumulative Cells Broken Over Time
    plt.subplot(1, 2, 1)
    plt.plot(range(1, len(energy_redistributed_per_timestep) + 1), 
             np.cumsum(energy_redistributed_per_timestep), marker='o')
    plt.title("Cumulative Cells Broken")
    plt.xlabel("Timestep")
    plt.ylabel("Cumulative Number of Cells")

    # 2. Energy Redistribution Visualization
    plt.subplot(1, 2, 2)
    plt.plot(range(1, len(energy_redistributed_per_timestep) + 1), 
             energy_redistributed_per_timestep, marker='o')
    plt.title("Energy Redistributed Per Timestep")
    plt.xlabel("Timestep")
    plt.ylabel("Total Energy Redistributed")

    plt.tight_layout()
    plt.show()

fracture_simulation()

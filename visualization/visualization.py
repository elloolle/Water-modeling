from matplotlib import animation
from matplotlib import cm
import matplotlib.pyplot as plt


# from matplotlib.ticker import LinearLocator

def animate_imshow(f, domain, anim_speed):
    fig, ax = plt.subplots()

    im = plt.imshow(f[0], animated=True, interpolation='bilinear',
                    cmap='seismic')

    def animate(n):
        frame = anim_speed * n
        im.set_array(f[frame])
        return fig

    anim = animation.FuncAnimation(fig, animate, frames=len(f) // anim_speed,
                                   interval=1, repeat=False, blit=True)
    plt.show()
    return anim


def simple_animate_surf(f, domain, anim_speed=1):
    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})

    ax.plot_surface(domain.xx, domain.yy, f[0])
    height = f[0].max() - f[0].min()
    ax.set_zlim(f[0].min() - 0.5 * height, f[0].max() + 0.5 * height)

    def animate(n):
        frame = anim_speed * n

        ax.cla()
        ax.plot_surface(domain.xx, domain.yy, f[frame])

        ax.set_zlim(f[0].min() - 0.5 * height, f[0].max() + 0.5 * height)
        return fig

    anim = animation.FuncAnimation(fig, animate,
                                   frames=len(f) // anim_speed, interval=1,
                                   repeat=False, blit=True)
    plt.show()

    return anim


def difficult_animate_surf(f, domain, anim_speed=1, title='Surface Animation',
                      cmap=cm.coolwarm,
                      azim=-135, elev=30, save_path=None, dpi=100):
    """
    Параметры:
        save_path (str): если указан, анимация сохраняется по этому пути (например, 'animation.gif')
        dpi (int): качество сохранения в точках на дюйм
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    height = f[0].max() - f[0].min()
    z_min = f[0].min() - 0.5 * height
    z_max = f[0].max() + 0.5 * height

    surf = ax.plot_surface(domain.xx, domain.yy, f[0],
                           cmap=cmap,
                           rstride=1, cstride=1,
                           linewidth=0.1,
                           antialiased=True,
                           alpha=0.8)

    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label='Height')
    ax.set_xlabel('X axis')
    ax.set_ylabel('Y axis')
    ax.set_zlabel('Z axis')
    ax.set_title(title)
    ax.view_init(elev=elev, azim=azim)
    ax.set_zlim(z_min, z_max)

    def animate(n):
        frame = anim_speed * n
        ax.cla()

        surf = ax.plot_surface(domain.xx, domain.yy, f[frame],
                               cmap=cmap,
                               rstride=1, cstride=1,
                               linewidth=0.1,
                               antialiased=True,
                               alpha=0.8)

        ax.set_xlabel('X axis')
        ax.set_ylabel('Y axis')
        ax.set_zlabel('Z axis')
        ax.set_title(title)
        ax.view_init(elev=elev, azim=azim)
        ax.set_zlim(z_min, z_max)

        return fig

    anim = animation.FuncAnimation(fig, animate, frames=len(f) // anim_speed,
                                   interval=1, repeat=False, blit=True)

    if save_path:
        anim.save(save_path, dpi=dpi)
        print(f"Анимация сохранена в {save_path}")

    plt.tight_layout()
    plt.show()

    return anim


def surf_field(f, domain, title='Surface Plot', cmap=cm.coolwarm,
               azim=-135, elev=30, save_path=None, dpi=300):
    """
    Параметры:
        save_path (str): если указан, график сохраняется по этому пути (например, 'plot.png')
        dpi (int): качество сохранения в точках на дюйм
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    surf = ax.plot_surface(domain.xx, domain.yy, f,
                           cmap=cmap,
                           rstride=1, cstride=1,
                           linewidth=0.1,
                           antialiased=True,
                           alpha=0.8)

    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label='Height')
    ax.set_xlabel('X axis')
    ax.set_ylabel('Y axis')
    ax.set_zlabel('Z axis')
    ax.set_title(title)
    ax.view_init(elev=elev, azim=azim)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"График сохранён в {save_path}")

    plt.show()

    return surf


def imshow_field(f, domain):
    fig, ax = plt.subplots()
    im = plt.imshow(f, animated=True, interpolation='bilinear', cmap='seismic')
    plt.show()
    return im

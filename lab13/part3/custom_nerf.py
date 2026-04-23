import os

os.environ["KERAS_BACKEND"] = "tensorflow"

# Setting random seed to obtain reproducible results.
import tensorflow as tf

tf.random.set_seed(42)

import glob

import imageio.v2 as imageio
import keras
import matplotlib.pyplot as plt
import numpy as np
from keras import layers
from tqdm import tqdm

# Initialize global variables.
AUTO = tf.data.AUTOTUNE
BATCH_SIZE = 5
NUM_SAMPLES = 32
POS_ENCODE_DIMS = 16
EPOCHS = 1000
IMGS_DIR = "src_imgs"
COLMAP_DIR = "colmap_text"
COLMAP_IMGS = os.path.join(COLMAP_DIR, "images.txt")
COLMAP_CAMERAS = os.path.join(COLMAP_DIR, "cameras.txt")
COLMAP_FRAMES = os.path.join(COLMAP_DIR, "frames.txt")
IMG_SIZE = (100, 100)
TRAINING_IMGS_DIR = "training_imgs"
IMG_SAVE_INTERVAL = 5


# Remove the old images in the directory to save the new ones during training.
if os.path.exists(TRAINING_IMGS_DIR):
    old_images = glob.glob(os.path.join(TRAINING_IMGS_DIR, "*.png"))
    for old_image in old_images:
        os.remove(old_image)


def load_colmap_image_id_to_name(images_txt_path):
    """Loads a mapping from COLMAP image IDs to image filenames."""
    image_id_to_name = {}
    with open(images_txt_path, "r") as f:
        metadata_line = True
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if metadata_line:
                parts = line.split()
                image_id = int(parts[0])
                image_name = " ".join(parts[9:])
                image_id_to_name[image_id] = image_name
            metadata_line = not metadata_line
    return image_id_to_name


image_id_to_name = load_colmap_image_id_to_name(COLMAP_IMGS)


# Rotation and translation to camera from world coordinates.
def get_homogenous_matrix(pose):
    # Pose is in format: QW, QX, QY, QZ, TX, TY, TZ
    qw, qx, qy, qz, tx, ty, tz = pose
    # Convert the quaternion to a rotation matrix.
    rot_matrix = np.array(
        [
            [1 - 2 * (qy**2 + qz**2), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx**2 + qz**2), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx**2 + qy**2)],
        ]
    )
    # Create the homogenous transformation matrix.
    homogenous_matrix = np.eye(4)
    homogenous_matrix[:3, :3] = rot_matrix
    homogenous_matrix[:3, 3] = [tx, ty, tz]
    return homogenous_matrix


# Load the camera poses from the dataset
with open(COLMAP_FRAMES, "r") as f:
    lines = f.readlines()
    frame_entries = []
    for line in lines:
        if line.startswith("#"):
            continue
        parts = line.split()
        pose_values = parts[2:9]
        num_data_ids = int(parts[9])

        # Match the CAMERA data ID with the image ID in colmap_images.txt to find the image file
        data_id = None
        for idx in range(num_data_ids):
            sensor_offset = 10 + (idx * 3)
            sensor_type = parts[sensor_offset]
            sensor_data_id = int(parts[sensor_offset + 2])
            if sensor_type == "CAMERA":
                data_id = sensor_data_id
                break

        if data_id is None:
            raise ValueError("Could not find CAMERA data ID in colmap_frames.txt")

        # Load the pose and convert it to a homogenous matrix.
        pose = [float(x) for x in pose_values]
        cam_to_world = get_homogenous_matrix(pose)

        # Convert the camera to world matrix to world to camera matrix
        world_to_cam = np.linalg.inv(cam_to_world)

        # Flip the y and z axis to convert from OpenCV coordinates to OpenGL coordinates.
        flip_mat = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
        nerf_pose = world_to_cam @ flip_mat
        nerf_pose = nerf_pose.astype(np.float32)

        image_name = image_id_to_name.get(data_id)
        if image_name is None:
            raise ValueError(f"Image ID {data_id} was not found in {COLMAP_IMGS}")
        image_path = os.path.join(IMGS_DIR, image_name)
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image path does not exist: {image_path}")

        frame_entries.append((data_id, image_path, nerf_pose))

frame_entries.sort(key=lambda item: item[0])
img_paths = [entry[1] for entry in frame_entries]
poses = np.stack([entry[2] for entry in frame_entries])

# Load the images into a numpy array using the same ordering as poses.
images = []
for path in img_paths:
    img = imageio.imread(path)
    img = tf.image.resize(img, IMG_SIZE).numpy()
    img = img.astype(np.float32) / 255.0
    images.append(img)
images = np.stack(images)

(num_images, H, W, _) = images.shape

# Get camera intrinsics from the dataset and scale them to the resized image resolution.
with open(COLMAP_CAMERAS, "r") as f:
    lines = f.readlines()
    for line in lines:
        # Skip the comment lines in the file
        if line.startswith("#"):
            continue
        parts = line.split()
        orig_width = float(parts[2])
        orig_height = float(parts[3])
        focal = float(parts[4])
        cx = float(parts[5])
        cy = float(parts[6])
        break

# Compute the scaling factors
scale_x = W / orig_width
scale_y = H / orig_height
focal_x = focal * scale_x
focal_y = focal * scale_y
principal_x = cx * scale_x
principal_y = cy * scale_y

# Plot a random image from the dataset for visualization.
# plt.imshow(images[np.random.randint(low=0, high=num_images)])
# plt.show()


def encode_position(x):
    """Encodes the position into its corresponding Fourier feature.

    Args:
        x: The input coordinate.

    Returns:
        Fourier features tensors of the position.
    """
    positions = [x]
    for i in range(POS_ENCODE_DIMS):
        for fn in [tf.sin, tf.cos]:
            positions.append(fn(2.0**i * x))
    return tf.concat(positions, axis=-1)


def get_rays(height, width, focal_x, focal_y, cx, cy, pose):
    """Computes origin point and direction vector of rays.

    Args:
        height: Height of the image.
        width: Width of the image.
        focal_x: Horizontal focal length between the image and camera.
        focal_y: Vertical focal length between the image and camera.
        cx: Principal point x-coordinate.
        cy: Principal point y-coordinate.
        pose: The pose matrix of the camera.

    Returns:
        Tuple of origin point and direction vector for rays.
    """
    # Build a meshgrid for the rays.
    i, j = tf.meshgrid(
        tf.range(width, dtype=tf.float32),
        tf.range(height, dtype=tf.float32),
        indexing="xy",
    )

    # Normalize the x axis coordinates.
    transformed_i = (i - cx) / focal_x

    # Normalize the y axis coordinates.
    transformed_j = (j - cy) / focal_y

    # Create the direction unit vectors.
    directions = tf.stack([transformed_i, -transformed_j, -tf.ones_like(i)], axis=-1)

    # Get the camera matrix.
    camera_matrix = pose[:3, :3]
    camera_origin = pose[:3, -1]

    # Get origins and directions for the rays.
    transformed_dirs = directions[..., None, :]
    camera_dirs = transformed_dirs * camera_matrix
    ray_directions = tf.reduce_sum(camera_dirs, axis=-1)
    ray_origins = tf.broadcast_to(camera_origin, tf.shape(ray_directions))

    # Return the origins and directions.
    return (ray_origins, ray_directions)


def render_flat_rays(ray_origins, ray_directions, near, far, num_samples, rand=False):
    """Renders the rays and flattens it.

    Args:
        ray_origins: The origin points for rays.
        ray_directions: The direction unit vectors for the rays.
        near: The near bound of the volumetric scene.
        far: The far bound of the volumetric scene.
        num_samples: Number of sample points in a ray.
        rand: Choice for randomising the sampling strategy.

    Returns:
       Tuple of flattened rays and sample points on each rays.
    """
    # Compute 3D query points.
    # Equation: r(t) = o+td -> Building the "t" here.
    t_vals = tf.linspace(near, far, num_samples)
    if rand:
        # Inject uniform noise into sample space to make the sampling
        # continuous.
        shape = list(ray_origins.shape[:-1]) + [num_samples]
        noise = tf.random.uniform(shape=shape) * (far - near) / num_samples
        t_vals = t_vals + noise

    # Equation: r(t) = o + td -> Building the "r" here.
    rays = ray_origins[..., None, :] + (
        ray_directions[..., None, :] * t_vals[..., None]
    )
    rays_flat = tf.reshape(rays, [-1, 3])
    rays_flat = encode_position(rays_flat)
    return (rays_flat, t_vals)


def map_fn(pose):
    """Maps individual pose to flattened rays and sample points.

    Args:
        pose: The pose matrix of the camera.

    Returns:
        Tuple of flattened rays and sample points corresponding to the
        camera pose.
    """
    (ray_origins, ray_directions) = get_rays(
        height=H,
        width=W,
        focal_x=focal_x,
        focal_y=focal_y,
        cx=principal_x,
        cy=principal_y,
        pose=pose,
    )
    (rays_flat, t_vals) = render_flat_rays(
        ray_origins=ray_origins,
        ray_directions=ray_directions,
        near=2.0,
        far=6.0,
        num_samples=NUM_SAMPLES,
        rand=True,
    )
    return (rays_flat, t_vals)


# Create the training split.
split_index = int(num_images * 0.8)

# Split the images into training and validation.
train_images = images[:split_index]
val_images = images[split_index:]

# Split the poses into training and validation.
train_poses = poses[:split_index]
val_poses = poses[split_index:]

# Make the training pipeline.
train_img_ds = tf.data.Dataset.from_tensor_slices(train_images)
train_pose_ds = tf.data.Dataset.from_tensor_slices(train_poses)
train_ray_ds = train_pose_ds.map(map_fn, num_parallel_calls=AUTO)
training_ds = tf.data.Dataset.zip((train_img_ds, train_ray_ds))
train_ds = (
    training_ds.shuffle(BATCH_SIZE)
    .batch(BATCH_SIZE, drop_remainder=True, num_parallel_calls=AUTO)
    .prefetch(AUTO)
)

# Make the validation pipeline.
val_img_ds = tf.data.Dataset.from_tensor_slices(val_images)
val_pose_ds = tf.data.Dataset.from_tensor_slices(val_poses)
val_ray_ds = val_pose_ds.map(map_fn, num_parallel_calls=AUTO)
validation_ds = tf.data.Dataset.zip((val_img_ds, val_ray_ds))
val_ds = (
    validation_ds.shuffle(BATCH_SIZE)
    .batch(BATCH_SIZE, drop_remainder=True, num_parallel_calls=AUTO)
    .prefetch(AUTO)
)


def get_nerf_model(num_layers, num_pos):
    """Generates the NeRF neural network.

    Args:
        num_layers: The number of MLP layers.
        num_pos: The number of dimensions of positional encoding.

    Returns:
        The `keras` model.
    """
    inputs = keras.Input(shape=(num_pos, 2 * 3 * POS_ENCODE_DIMS + 3))
    x = inputs
    for i in range(num_layers):
        x = layers.Dense(units=64, activation="relu")(x)
        if i % 4 == 0 and i > 0:
            # Inject residual connection.
            x = layers.concatenate([x, inputs], axis=-1)
    outputs = layers.Dense(units=4)(x)
    return keras.Model(inputs=inputs, outputs=outputs)


def render_rgb_depth(model, rays_flat, t_vals, rand=True, train=True):
    """Generates the RGB image and depth map from model prediction.

    Args:
        model: The MLP model that is trained to predict the rgb and
            volume density of the volumetric scene.
        rays_flat: The flattened rays that serve as the input to
            the NeRF model.
        t_vals: The sample points for the rays.
        rand: Choice to randomise the sampling strategy.
        train: Whether the model is in the training or testing phase.

    Returns:
        Tuple of rgb image and depth map.
    """
    # Get the predictions from the nerf model and reshape it.
    if train:
        predictions = model(rays_flat)
    else:
        predictions = model.predict(rays_flat)
    predictions = tf.reshape(predictions, shape=(BATCH_SIZE, H, W, NUM_SAMPLES, 4))

    # Slice the predictions into rgb and sigma.
    rgb = tf.sigmoid(predictions[..., :-1])
    sigma_a = tf.nn.relu(predictions[..., -1])

    # Get the distance of adjacent intervals.
    delta = t_vals[..., 1:] - t_vals[..., :-1]
    # delta shape = (num_samples)
    if rand:
        delta = tf.concat(
            [delta, tf.broadcast_to([1e10], shape=(BATCH_SIZE, H, W, 1))], axis=-1
        )
        alpha = 1.0 - tf.exp(-sigma_a * delta)
    else:
        delta = tf.concat(
            [delta, tf.broadcast_to([1e10], shape=(BATCH_SIZE, 1))], axis=-1
        )
        alpha = 1.0 - tf.exp(-sigma_a * delta[:, None, None, :])

    # Get transmittance.
    exp_term = 1.0 - alpha
    epsilon = 1e-10
    transmittance = tf.math.cumprod(exp_term + epsilon, axis=-1, exclusive=True)
    weights = alpha * transmittance
    rgb = tf.reduce_sum(weights[..., None] * rgb, axis=-2)

    if rand:
        depth_map = tf.reduce_sum(weights * t_vals, axis=-1)
    else:
        depth_map = tf.reduce_sum(weights * t_vals[:, None, None], axis=-1)
    return (rgb, depth_map)


class NeRF(keras.Model):
    def __init__(self, nerf_model):
        super().__init__()
        self.nerf_model = nerf_model

    def compile(self, optimizer, loss_fn):
        super().compile()
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.loss_tracker = keras.metrics.Mean(name="loss")
        self.psnr_metric = keras.metrics.Mean(name="psnr")

    def train_step(self, inputs):
        # Get the images and the rays.
        (images, rays) = inputs
        (rays_flat, t_vals) = rays

        with tf.GradientTape() as tape:
            # Get the predictions from the model.
            rgb, _ = render_rgb_depth(
                model=self.nerf_model, rays_flat=rays_flat, t_vals=t_vals, rand=True
            )
            loss = self.loss_fn(images, rgb)

        # Get the trainable variables.
        trainable_variables = self.nerf_model.trainable_variables

        # Get the gradeints of the trainiable variables with respect to the loss.
        gradients = tape.gradient(loss, trainable_variables)

        # Apply the grads and optimize the model.
        self.optimizer.apply_gradients(zip(gradients, trainable_variables))

        # Get the PSNR of the reconstructed images and the source images.
        psnr = tf.image.psnr(images, rgb, max_val=1.0)

        # Compute our own metrics
        self.loss_tracker.update_state(loss)
        self.psnr_metric.update_state(psnr)
        return {"loss": self.loss_tracker.result(), "psnr": self.psnr_metric.result()}

    def test_step(self, inputs):
        # Get the images and the rays.
        (images, rays) = inputs
        (rays_flat, t_vals) = rays

        # Get the predictions from the model.
        rgb, _ = render_rgb_depth(
            model=self.nerf_model, rays_flat=rays_flat, t_vals=t_vals, rand=True
        )
        loss = self.loss_fn(images, rgb)

        # Get the PSNR of the reconstructed images and the source images.
        psnr = tf.image.psnr(images, rgb, max_val=1.0)

        # Compute our own metrics
        self.loss_tracker.update_state(loss)
        self.psnr_metric.update_state(psnr)
        return {"loss": self.loss_tracker.result(), "psnr": self.psnr_metric.result()}

    @property
    def metrics(self):
        return [self.loss_tracker, self.psnr_metric]


test_imgs, test_rays = next(iter(train_ds))
test_rays_flat, test_t_vals = test_rays

loss_list = []


class TrainMonitor(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        loss = logs["loss"]
        loss_list.append(loss)
        test_recons_images, depth_maps = render_rgb_depth(
            model=self.model.nerf_model,
            rays_flat=test_rays_flat,
            t_vals=test_t_vals,
            rand=True,
            train=False,
        )

        # Only save the images every `IMG_SAVE_INTERVAL` epochs
        if epoch % IMG_SAVE_INTERVAL != 0:
            return

        # Plot the rgb, depth and the loss plot.
        fig, ax = plt.subplots(nrows=1, ncols=3, figsize=(20, 5))
        ax[0].imshow(keras.utils.array_to_img(test_recons_images[0]))
        ax[0].set_title(f"Predicted Image: {epoch:03d}")

        ax[1].imshow(keras.utils.array_to_img(depth_maps[0, ..., None]))
        ax[1].set_title(f"Depth Map: {epoch:03d}")

        ax[2].plot(loss_list)
        ax[2].set_xticks(np.arange(0, EPOCHS + 1, 5.0))
        ax[2].set_title(f"Loss Plot: {epoch:03d}")

        fig.savefig(f"{TRAINING_IMGS_DIR}/{epoch:03d}.png")
        # plt.show()
        plt.close()


num_pos = H * W * NUM_SAMPLES
nerf_model = get_nerf_model(num_layers=8, num_pos=num_pos)

model = NeRF(nerf_model)
model.compile(
    optimizer=keras.optimizers.Adam(), loss_fn=keras.losses.MeanSquaredError()
)


# Create a directory to save the images during training.
if not os.path.exists(TRAINING_IMGS_DIR):
    os.makedirs(TRAINING_IMGS_DIR)

model.fit(
    train_ds,
    validation_data=val_ds,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    callbacks=[TrainMonitor()],
)


def create_gif(path_to_images, name_gif):
    filenames = glob.glob(path_to_images)
    filenames = sorted(filenames)
    images = []
    for filename in tqdm(filenames):
        images.append(imageio.imread(filename))
    kargs = {"duration": 0.25}
    imageio.mimsave(name_gif, images, "GIF", **kargs)


create_gif(f"{TRAINING_IMGS_DIR}/*.png", "training.gif")

# Save the model for future inference.
model.nerf_model.save("nerf_model.keras")

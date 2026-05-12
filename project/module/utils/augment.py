import torch
import torch.nn.functional as F

class BatchAugmentation(torch.nn.Module):
    def __init__(self, augment_strength=1.0, augment_only_affine=False, augment_only_intensity=False):
        super().__init__()
        self.strength = augment_strength
        self.only_affine = augment_only_affine
        self.only_intensity = augment_only_intensity
        
        # Affine parameter ranges
        self.rotate_range = 0.175 * (1.0 if self.strength <= 1 else self.strength) # Radian
        self.scale_range = 0.1
        self.prob_affine = 0.5 if self.strength <= 1 else 0.8
        
        # Noise parameters
        self.prob_noise = 0.3 if self.strength <= 1 else 0.8
        self.std_noise = 0.1 * (1.0 if self.strength <= 1 else self.strength)
        
        # Smoothing parameters (Gaussian kernel pre-built)
        self.prob_smooth = 0.1
        self.sigma_range = (0.0, 0.5)
        # Build a 3x3x3 Gaussian kernel (separable approximation for speed)
        self.register_buffer('smooth_kernel', self._create_gaussian_kernel(kernel_size=3, sigma=0.5))

    def _create_gaussian_kernel(self, kernel_size=3, sigma=0.5):
        # Build a simple 3D Gaussian kernel
        x_coord = torch.arange(kernel_size)
        x_grid = x_coord.repeat(kernel_size).view(kernel_size, kernel_size)
        y_grid = x_grid.t()
        xy_grid = torch.stack([x_grid, y_grid], dim=-1).float()
        mean = (kernel_size - 1)/2.
        variance = sigma**2.
        
        # Expand 2D kernel to 3D
        kernel_2d = torch.exp(-torch.sum((xy_grid - mean)**2., dim=-1) / (2*variance))
        kernel_2d = kernel_2d / torch.sum(kernel_2d)
        kernel_3d = kernel_2d.unsqueeze(0) * kernel_2d.unsqueeze(1) * kernel_2d.unsqueeze(2) # Approximate
        kernel_3d = kernel_3d / torch.sum(kernel_3d)
        return kernel_3d.view(1, 1, kernel_size, kernel_size, kernel_size)

    def forward(self, img):
        B, C, H, W, D, T = img.shape
        x = img.permute(0, 1, 5, 2, 3, 4).reshape(B, C * T, H, W, D)
        
        # [Important] torch.compile may handle no_grad() automatically; we keep it explicit.
        with torch.no_grad():
            
            # =========================================================
            # 1. Affine (branchless: mask-out non-selected samples instead of if-branching)
            # =========================================================
            if not self.only_intensity:
                # (1) Generate random numbers for every batch element (no conditionals)
                do_affine = torch.rand(B, device=x.device) < self.prob_affine
                
                # (2) Build affine matrices for the whole batch
                theta = torch.eye(3, 4, device=x.device, dtype=x.dtype).unsqueeze(0).repeat(B, 1, 1)
                scales = 1.0 + (torch.rand(B, 3, device=x.device, dtype=x.dtype) * 2 - 1) * self.scale_range
                rot_angles = (torch.rand(B, 3, device=x.device, dtype=x.dtype) * 2 - 1) * self.rotate_range
                c, s = torch.cos(rot_angles), torch.sin(rot_angles)
                
                # Rows 1, 2, 3 (whole-batch compute)
                theta[:, 0, 0] = c[:, 1] * c[:, 2] * scales[:, 0]
                theta[:, 0, 1] = (c[:, 0] * s[:, 2] + s[:, 0] * s[:, 1] * c[:, 2]) 
                theta[:, 0, 2] = (s[:, 0] * s[:, 2] - c[:, 0] * s[:, 1] * c[:, 2])
                theta[:, 1, 0] = -c[:, 1] * s[:, 2]
                theta[:, 1, 1] = (c[:, 0] * c[:, 2] - s[:, 0] * s[:, 1] * s[:, 2]) * scales[:, 1]
                theta[:, 1, 2] = (s[:, 0] * c[:, 2] + c[:, 0] * s[:, 1] * s[:, 2])
                theta[:, 2, 0] = s[:, 1]
                theta[:, 2, 1] = -s[:, 0] * c[:, 1]
                theta[:, 2, 2] = c[:, 0] * c[:, 1] * scales[:, 2]

                # (3) [Key] Overwrite non-applied samples with the identity matrix (branchless)
                identity = torch.eye(3, 4, device=x.device, dtype=x.dtype).unsqueeze(0).repeat(B, 1, 1)
                # Where do_affine is False the matrix becomes identity, leaving the image unchanged.
                theta = torch.where(do_affine.view(B, 1, 1), theta, identity)

                # (4) Apply grid_sample (identity rows produce in-place interpolation).
                grid = F.affine_grid(theta, x.size(), align_corners=False)
                x = F.grid_sample(x, grid, mode='bilinear', padding_mode='border', align_corners=False)

            # =========================================================
            # 2. Gaussian noise (masked; time-frozen / static noise across time)
            # =========================================================
            if not self.only_affine:
                do_noise = torch.rand(B, 1, 1, 1, 1, device=x.device) < self.prob_noise
                
                # 1) Generate noise for a single time point (T=1): (B, C, H, W, D)
                base_noise = torch.randn(B, C, H, W, D, device=x.device, dtype=x.dtype)
                
                # 2) Replicate along the temporal axis (T): (B, C*T, H, W, D)
                # repeat_interleave yields [C1, C1... C2, C2...] order, 
                # which exactly matches the reshape ordering of x above.
                noise = base_noise.repeat_interleave(T, dim=1)
                
                # 3) Apply (masked)
                x = x + (noise * self.std_noise * do_noise)

            # =========================================================
            # 3. Gaussian smoothing (masked)
            # =========================================================
            if not self.only_affine:
                do_smooth = torch.rand(B, device=x.device) < self.prob_smooth
                
                # (1) Convolve the entire batch (less efficient per-op, but better torch.compile fusion)
                channels = C * T
                kernel = self.smooth_kernel.repeat(channels, 1, 1, 1, 1).to(dtype=x.dtype)
                x_smooth = F.conv3d(x, kernel, padding=1, groups=channels)
                
                # (2) Selectively merge with torch.where
                mask = do_smooth.view(B, 1, 1, 1, 1)
                x = torch.where(mask, x_smooth, x)

        x = x.view(B, C, T, H, W, D).permute(0, 1, 3, 4, 5, 2)
        return x
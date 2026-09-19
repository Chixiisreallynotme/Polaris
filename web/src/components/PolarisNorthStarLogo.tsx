import React from "react";

interface PolarisNorthStarLogoProps {
  className?: string;
  size?: number;
}

export const PolarisNorthStarLogo: React.FC<PolarisNorthStarLogoProps> = ({
  className = "h-8 w-8",
  size = 32,
}) => {
  // 8-point asymmetric North Star with golden ratio phi = 1.618 elongated vertical axis
  // Faceted central diamond core with cyan (#38BDF8) to indigo (#6366F1) gradient micro-glow
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 100 100"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-label="Polaris Sovereign Intelligence Logo"
      role="img"
    >
      <defs>
        {/* Cyan to Indigo primary gradient */}
        <linearGradient id="polaris-stellar-core" x1="50" y1="10" x2="50" y2="90" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#38BDF8" />
          <stop offset="50%" stopColor="#818CF8" />
          <stop offset="100%" stopColor="#6366F1" />
        </linearGradient>

        {/* Facet highlights */}
        <linearGradient id="facet-light" x1="35" y1="35" x2="65" y2="65" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#E0F2FE" stopOpacity="0.95" />
          <stop offset="100%" stopColor="#38BDF8" stopOpacity="0.4" />
        </linearGradient>

        <linearGradient id="facet-shadow" x1="65" y1="35" x2="35" y2="65" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#4338CA" stopOpacity="0.8" />
          <stop offset="100%" stopColor="#1E1B4B" stopOpacity="0.95" />
        </linearGradient>

        {/* Outer radial micro-glow */}
        <radialGradient id="polaris-micro-glow" cx="50" cy="50" r="45" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#38BDF8" stopOpacity="0.35" />
          <stop offset="60%" stopColor="#6366F1" stopOpacity="0.15" />
          <stop offset="100%" stopColor="#060709" stopOpacity="0" />
        </radialGradient>
      </defs>

      {/* Atmospheric Micro-Glow Halo */}
      <circle cx="50" cy="50" r="42" fill="url(#polaris-micro-glow)" />

      {/* Asymmetric 8-Point Star Rays (North Ray phi-scaled to y=5, South to y=85, East/West to x=80/20) */}
      {/* Primary Vertical Ray (North-South, North elongated phi=1.618) */}
      <path
        d="M50 5 L55 42 L68 50 L55 58 L50 88 L45 58 L32 50 L45 42 Z"
        fill="url(#polaris-stellar-core)"
      />

      {/* Secondary Diagonal 4-Point Star Rays */}
      <path
        d="M50 25 L56 44 L75 50 L56 56 L50 75 L44 56 L25 50 L44 44 Z"
        fill="url(#facet-light)"
        opacity="0.85"
      />

      {/* Faceted Central Diamond Core */}
      {/* Top-Left Facet */}
      <polygon points="50,38 50,50 40,50" fill="url(#facet-light)" />
      {/* Top-Right Facet */}
      <polygon points="50,38 60,50 50,50" fill="#BAE6FD" />
      {/* Bottom-Right Facet */}
      <polygon points="50,50 60,50 50,62" fill="url(#facet-shadow)" />
      {/* Bottom-Left Facet */}
      <polygon points="50,50 50,62 40,50" fill="#4F46E5" />

      {/* Specular Center Point */}
      <circle cx="50" cy="50" r="2.2" fill="#FFFFFF" />
    </svg>
  );
};

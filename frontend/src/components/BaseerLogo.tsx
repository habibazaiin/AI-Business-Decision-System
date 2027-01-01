import { useId } from "react";

interface BaseerLogoProps {
  className?: string;
}

export function BaseerLogo({ className = "w-9 h-9" }: BaseerLogoProps) {
  const uid = useId().replace(/:/g, "");
  const ringGradId = `baseer-ring-${uid}`;
  const arrowGradId = `baseer-arrow-${uid}`;

  return (
    <svg
      className={className}
      viewBox="0 0 120 120"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-label="BASEER logo"
    >
      <defs>
        <linearGradient
          id={ringGradId}
          x1="16"
          y1="18"
          x2="82"
          y2="86"
          gradientUnits="userSpaceOnUse"
        >
          <stop offset="0%" stopColor="#6366f1" />
          <stop offset="100%" stopColor="#8b5cf6" />
        </linearGradient>
        <linearGradient
          id={arrowGradId}
          x1="28"
          y1="68"
          x2="104"
          y2="18"
          gradientUnits="userSpaceOnUse"
        >
          <stop offset="0%" stopColor="#10b981" />
          <stop offset="100%" stopColor="#38bdf8" />
        </linearGradient>
      </defs>

      {/* Soft translucent inner lens */}
      <circle cx="51" cy="52" r="24" fill="rgba(99, 102, 241, 0.18)" />

      {/* Thick magnifying-glass ring with top-right gap for the rising arrow */}
      <path
        d="M 80 35 A 34 34 0 1 0 85 52"
        stroke={`url(#${ringGradId})`}
        strokeWidth="11"
        strokeLinecap="round"
        fill="none"
      />

      {/* Handle connector stem */}
      <path
        d="M 73 79 L 81 89"
        stroke="#6366f1"
        strokeWidth="9"
        strokeLinecap="round"
      />

      {/* Handle grip */}
      <path
        d="M 83 91 L 96 106"
        stroke="#818cf8"
        strokeWidth="13"
        strokeLinecap="round"
      />

      {/* Zigzag analytics arrow breaking out top-right */}
      <path
        d="M 29 67 L 48 49 L 62 58 L 93 26"
        stroke={`url(#${arrowGradId})`}
        strokeWidth="7.5"
        strokeLinecap="round"
        strokeLinejoin="round"
        fill="none"
      />

      {/* Arrowhead */}
      <polygon points="103,16 84,22 97,35" fill="#38bdf8" />
    </svg>
  );
}

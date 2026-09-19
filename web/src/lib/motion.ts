/**
 * Emil Kowalski Motion Primitives for Polaris Sovereign Cockpit.
 * Grounded in physical spring dynamics: stiffness k=180, damping c=22.
 */

export const POLARIS_SPRING = {
  type: "spring",
  stiffness: 180,
  damping: 22,
  mass: 1.0,
} as const;

export const POLARIS_SPRING_SNAPPY = {
  type: "spring",
  stiffness: 240,
  damping: 24,
  mass: 0.8,
} as const;

export const POLARIS_SPRING_GENTLE = {
  type: "spring",
  stiffness: 120,
  damping: 18,
  mass: 1.2,
} as const;

export const fadeInScale = {
  initial: { opacity: 0, scale: 0.96, y: 4 },
  animate: { opacity: 1, scale: 1, y: 0, transition: POLARIS_SPRING },
  exit: { opacity: 0, scale: 0.97, y: 2, transition: { duration: 0.15 } },
};

export const drawerSlideUp = {
  initial: { y: "100%", opacity: 0 },
  animate: { y: 0, opacity: 1, transition: POLARIS_SPRING },
  exit: { y: "100%", opacity: 0, transition: { duration: 0.2 } },
};

export const toastSpring = {
  initial: { opacity: 0, y: 16, scale: 0.95 },
  animate: { opacity: 1, y: 0, scale: 1, transition: POLARIS_SPRING_SNAPPY },
  exit: { opacity: 0, scale: 0.9, y: 8, transition: { duration: 0.15 } },
};

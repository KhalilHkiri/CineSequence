import { createContext, useContext } from "react";
import type { Movie } from "./api";

interface AppContextValue {
  hasPosters: boolean;
  ratingOf: (movie: Movie) => number | null;
  rate: (movie: Movie, rating: number | null) => void;
  open: (movie: Movie) => void;
}

export const AppContext = createContext<AppContextValue | null>(null);

export function useApp(): AppContextValue {
  const value = useContext(AppContext);
  if (!value) throw new Error("useApp must be used inside AppContext");
  return value;
}

import { useCallback, useEffect, useState } from "react";
import type { Movie } from "./api";

export interface RatedMovie {
  movie: Movie;
  rating: number;
}

const STORAGE_KEY = "personal-netflix.ratings";

function loadRatings(): RatedMovie[] {
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "[]");
    return Array.isArray(saved) ? (saved as RatedMovie[]) : [];
  } catch {
    return [];
  }
}

/** The visitor's ratings, newest first. They are kept in this browser only. */
export function useRatings() {
  const [ratings, setRatings] = useState(loadRatings);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(ratings));
    } catch {
      // Storage can be blocked or full. The ratings then last until the page closes.
    }
  }, [ratings]);

  const rate = useCallback((movie: Movie, rating: number | null) => {
    setRatings((current) => {
      const others = current.filter((item) => item.movie.id !== movie.id);
      return rating === null ? others : [{ movie, rating }, ...others];
    });
  }, []);

  return { ratings, rate, clear: useCallback(() => setRatings([]), []) };
}

interface Loadable<T> {
  data: T | null;
  failed: boolean;
  loading: boolean;
  retry: () => void;
}

/** Load data whenever `load` changes. Old data stays visible until the new data arrives. */
export function useLoad<T>(load: (signal: AbortSignal) => Promise<T>): Loadable<T> {
  const [state, setState] = useState<Omit<Loadable<T>, "retry">>({
    data: null,
    failed: false,
    loading: true,
  });
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setState((current) => ({ ...current, failed: false, loading: true }));
    load(controller.signal).then(
      (data) => {
        if (!controller.signal.aborted) setState({ data, failed: false, loading: false });
      },
      () => {
        if (!controller.signal.aborted) setState({ data: null, failed: true, loading: false });
      },
    );
    return () => controller.abort();
  }, [load, attempt]);

  return { ...state, retry: () => setAttempt((count) => count + 1) };
}

export function useDebounced<T>(value: T, delay: number): T {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setDebounced(value), delay);
    return () => clearTimeout(timer);
  }, [value, delay]);
  return debounced;
}

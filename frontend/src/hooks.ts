import { useCallback, useEffect, useRef, useState } from "react";
import { api, type Movie, type MovieRating } from "./api";

export interface RatedMovie {
  movie: Movie;
  rating: number;
}

const STORAGE_KEY = "cinesequence.ratings";
const VISITOR_KEY = "cinesequence.visitor";
const SHARE_DELAY = 1000;

function loadRatings(): RatedMovie[] {
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "[]");
    return Array.isArray(saved) ? (saved as RatedMovie[]) : [];
  } catch {
    return [];
  }
}

/** The visitor's ratings, newest first. They are kept in this browser. */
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

export function toRequest(ratings: RatedMovie[]): MovieRating[] {
  return ratings.map(({ movie, rating }) => ({ movie_id: movie.id, rating }));
}

/** Whether the visitor shares their ratings for training. Off until they turn it on. */
export function useSharing(ratings: RatedMovie[], available: boolean) {
  // A random id, created only for visitors who share. It lets them delete their ratings again.
  const [visitorId, setVisitorId] = useState(() => {
    try {
      return localStorage.getItem(VISITOR_KEY);
    } catch {
      return null;
    }
  });
  const [failed, setFailed] = useState(false);
  // One request at a time, so that an older one cannot overwrite a newer one.
  const last = useRef<Promise<unknown>>(Promise.resolve());
  const send = useCallback((id: string, shared: RatedMovie[]) => {
    const next = last.current.then(() => api.share(id, toRequest(shared)));
    last.current = next.catch(() => undefined);
    return next;
  }, []);

  useEffect(() => {
    if (!available || !visitorId) return;
    const timer = setTimeout(() => {
      send(visitorId, ratings).then(
        () => setFailed(false),
        () => setFailed(true),
      );
    }, SHARE_DELAY);
    return () => clearTimeout(timer);
  }, [available, visitorId, ratings, send]);

  const start = () => {
    const id = crypto.randomUUID();
    try {
      localStorage.setItem(VISITOR_KEY, id);
    } catch {
      // Without storage we could not delete the ratings later, so we do not share them.
      setFailed(true);
      return;
    }
    setFailed(false);
    setVisitorId(id);
  };
  const stop = async () => {
    if (!visitorId) return;
    setVisitorId(null); // Stops a waiting update from sharing the ratings again
    try {
      await send(visitorId, []);
      localStorage.removeItem(VISITOR_KEY);
      setFailed(false);
    } catch {
      setVisitorId(visitorId); // The ratings are still on the server, so the switch stays on.
      setFailed(true);
    }
  };
  return { sharing: visitorId !== null, failed, toggle: visitorId ? stop : start };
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

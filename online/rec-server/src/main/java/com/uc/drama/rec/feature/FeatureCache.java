package com.uc.drama.rec.feature;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Optional;
import java.util.function.Supplier;

import org.springframework.stereotype.Component;

/**
 * 模块：进程内特征缓存
 * 作用：小容量 LRU，缓存特征查询与向量检索结果。
 */
@Component
public class FeatureCache {

    private static final int DEFAULT_CAPACITY = 1024;

    private final Object lock = new Object();
    private final int capacity;
    private final Map<String, Object> entries;

    public FeatureCache() {
        this(DEFAULT_CAPACITY);
    }

    public FeatureCache(int capacity) {
        this.capacity = Math.max(16, capacity);
        this.entries = new LinkedHashMap<>(this.capacity, 0.75f, true) {
            @Override
            protected boolean removeEldestEntry(Map.Entry<String, Object> eldest) {
                return size() > FeatureCache.this.capacity;
            }
        };
    }

    @SuppressWarnings("unchecked")
    public <T> Optional<T> get(String key) {
        synchronized (lock) {
            Object value = entries.get(key);
            return value == null ? Optional.empty() : Optional.of((T) value);
        }
    }

    public void put(String key, Object value) {
        if (key == null || value == null) {
            return;
        }
        synchronized (lock) {
            entries.put(key, value);
        }
    }

    public <T> T getOrLoad(String key, Supplier<T> loader) {
        Optional<T> cached = get(key);
        if (cached.isPresent()) {
            return cached.get();
        }
        T value = loader.get();
        if (value != null) {
            put(key, value);
        }
        return value;
    }

    public void clear() {
        synchronized (lock) {
            entries.clear();
        }
    }

    public int size() {
        synchronized (lock) {
            return entries.size();
        }
    }
}

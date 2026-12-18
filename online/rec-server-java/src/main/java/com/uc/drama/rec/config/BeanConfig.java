package com.uc.drama.rec.config;

import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;

import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

/**
 * 模块：Spring Bean 配置
 * 作用：注册召回线程池等基础 Bean。
 */
@Configuration
public class BeanConfig {

    @Bean(destroyMethod = "shutdown")
    public ExecutorService recallExecutor(RecProperties properties) {
        AtomicInteger sequence = new AtomicInteger();
        return Executors.newFixedThreadPool(properties.recallThreads(), runnable -> {
            Thread thread = new Thread(runnable, "recall-" + sequence.incrementAndGet());
            thread.setDaemon(true);
            return thread;
        });
    }
}

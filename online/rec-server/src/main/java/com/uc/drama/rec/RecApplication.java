package com.uc.drama.rec;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.boot.context.properties.ConfigurationPropertiesScan;

/**
 * 模块：在线服务启动入口
 * 作用：启动 Spring Boot rec-server。
 */
@SpringBootApplication
@ConfigurationPropertiesScan
public class RecApplication {

    public static void main(String[] args) {
        SpringApplication.run(RecApplication.class, args);
    }
}
